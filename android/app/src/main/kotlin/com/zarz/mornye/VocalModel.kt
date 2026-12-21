package com.zarz.mornye

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtHardwareDevice
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.InterruptedIOException
import java.net.HttpURLConnection
import java.net.URI
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest
import java.util.EnumSet
import java.util.Properties
import kotlin.math.PI
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * One [VocalModelKind] open in ONNX Runtime; [VocalModelStore] picks and
 * opens it. Runs on one worker thread.
 *
 * An accelerator that fails while a song plays is replaced by the CPU, and
 * [onDemoted] lets the owner look for a better fit.
 */
internal class VocalModel(
    val kind: VocalModelKind,
    val threads: Int,
    private val store: VocalModelStore,
    private val environment: OrtEnvironment,
    private var session: OrtSession,
    backend: VocalBackend,
    private val onDemoted: () -> Unit,
) : AutoCloseable {
    private val spectrum = VocalSpectrum(kind.fftSize, kind.bins)
    private val features = FloatArray(spectrum.tensorSize)

    /** The song's spectrum, for [cleanResidue]. */
    private val mixture by lazy { FloatArray(spectrum.tensorSize) }
    private val inputBuffer = tensorBuffer(kind)
    private val outputBuffer = tensorBuffer(kind)
    private val input = OnnxTensor.createTensor(environment, inputBuffer, tensorShape(kind))
    private val output = OnnxTensor.createTensor(environment, outputBuffer, tensorShape(kind))

    // The same buffers with the last two axes swapped, for [VocalBackend.swapsAxes]. Made
    // here, while the buffers are still at their start: a tensor wraps what remains of them.
    private val swappedInput = OnnxTensor.createTensor(environment, inputBuffer, tensorShape(kind, swapped = true))
    private val swappedOutput = OnnxTensor.createTensor(environment, outputBuffer, tensorShape(kind, swapped = true))
    private val swapped by lazy { FloatArray(spectrum.tensorSize) }
    private var closed = false

    @Volatile var backend = backend
        private set

    /** Milliseconds the last window took, transforms included. */
    @Volatile var lastRunMs = 0L
        private set

    /** Running average of [lastRunMs]; 0 until [WARM_RUNS] windows have run. */
    @Volatile var recentMs = 0L
        private set
    private var averageMs = 0L
    private var runs = 0

    /**
     * Writes the vocals of [stereo] into [vocals]. [cleanup] is
     * [cleanResidue]'s amount: it takes the remains of the vocals out of the
     * accompaniment, or with [keepVocals] the other way round.
     */
    @Synchronized
    fun separate(stereo: FloatArray, vocals: FloatArray, cleanup: Float, keepVocals: Boolean) {
        check(!closed) { "Vocal model is closed" }
        val start = SystemClock.elapsedRealtime()
        spectrum.forward(stereo, features)
        if (cleanup > 0f) features.copyInto(mixture)
        try {
            run(session, features)
        } catch (error: Exception) {
            if (!backend.accelerator) throw error
            Log.w(TAG, "Vocal backend ${backend.id} failed; switching to the CPU", error)
            store.refuse(kind, backend)
            val fallback = store.openSession(kind, VocalBackend.CPU, threads)
            session.closeQuietly()
            session = fallback
            backend = VocalBackend.CPU
            runs = 0
            recentMs = 0
            spectrum.forward(stereo, features)
            run(session, features)
            onDemoted()
        }
        // Bins the model does not see belong to the accompaniment.
        spectrum.inverse(features, vocals, kind.compensation, keepOutside = kind.instrumental)
        if (kind.instrumental) for (i in vocals.indices) vocals[i] = stereo[i] - vocals[i]
        if (cleanup > 0f) {
            spectrum.forward(vocals, features)
            cleanResidue(mixture, features, keepVocals, cleanup)
            spectrum.inverse(features, vocals)
        }
        val elapsed = SystemClock.elapsedRealtime() - start
        lastRunMs = elapsed
        runs++
        averageMs = if (runs == 1) elapsed else (3 * averageMs + elapsed) / 4
        if (runs >= WARM_RUNS) recentMs = averageMs
    }

    /** Runs [session] on [tensor] in place, rejecting NaN and infinity. */
    private fun run(session: OrtSession, tensor: FloatArray) {
        val swap = backend.swapsAxes
        inputBuffer.rewind()
        if (swap) {
            swapLastAxes(tensor, swapped, 4, kind.bins, VocalSpectrum.TIME_STEPS)
            inputBuffer.put(swapped)
        } else {
            inputBuffer.put(tensor)
        }
        val inTensor = if (swap) swappedInput else input
        val outTensor = if (swap) swappedOutput else output
        session.run(mapOf(session.inputNames.single() to inTensor), mapOf(session.outputNames.single() to outTensor)).close()
        outputBuffer.rewind()
        if (swap) {
            outputBuffer.get(swapped)
            swapLastAxes(swapped, tensor, 4, VocalSpectrum.TIME_STEPS, kind.bins)
        } else {
            outputBuffer.get(tensor)
        }
        for (value in tensor) if (!value.isFinite()) throw IOException("The vocal model returned a non-finite value")
    }

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true
        input.close()
        output.close()
        swappedInput.close()
        swappedOutput.close()
        session.closeQuietly()
    }

    private companion object {
        const val TAG = "VocalSeparation"
        const val WARM_RUNS = 3
    }
}

/**
 * The models on this phone: downloads them, times their backends and opens
 * the one that fits.
 *
 * Timing a model tries the CPU, then, when that is not fast enough, the
 * Hexagon NPU through Qualcomm's QNN (compiled once for the phone and kept),
 * the GPU through WebGPU, NNAPI, and XNNPACK. The NPU leaves the GPU to the
 * screen, so lyrics and animations stay smooth while it separates. An
 * accelerator must match the CPU's output. The times are kept per device
 * build and runtime version.
 *
 * A backend that crashes the process is skipped next time. The marker it
 * leaves says little when the app was closed meanwhile, as while the NPU
 * compiles for a minute, so Android's reason for the exit decides (see
 * [VocalExit]). One that needs more memory than is free is not tried at all.
 */
internal class VocalModelStore(private val context: Context) {
    private val directory = File(context.noBackupFilesDir, "vocal-separation")
    private val environment by lazy {
        OrtEnvironment.getEnvironment().also { environment ->
            // The plugin has an NPU only on a Snapdragon; other phones keep the rest.
            if (Build.VERSION.SDK_INT >= 31) {
                try {
                    val library = File(context.applicationInfo.nativeLibraryDir, QNN_LIBRARY)
                    if (library.isFile) environment.registerExecutionProviderLibrary(QNN_PROVIDER, library.path)
                } catch (error: Throwable) {
                    Log.i(TAG, "No Qualcomm NPU: ${error.message}")
                }
            }
        }
    }

    /** The backends of this phone and runtime. Loads the runtime the first time. */
    val available: Set<VocalBackend> by lazy {
        val providers = OrtEnvironment.getAvailableProviders()
        buildSet {
            add(VocalBackend.CPU)
            if (OrtProvider.XNNPACK in providers) add(VocalBackend.XNNPACK)
            if (OrtProvider.WEBGPU in providers) add(VocalBackend.WEBGPU)
            if (npuDevices().isNotEmpty()) {
                add(VocalBackend.QNN)
            } else if (OrtProvider.NNAPI in providers && Build.VERSION.SDK_INT >= 29) {
                add(VocalBackend.NNAPI)
            }
        }
    }
    private val cache by lazy {
        val models = VocalModelKind.entries.joinToString("|") { it.sha256 }
        val key = "${Build.FINGERPRINT}|$models|${environment.version}|$POLICY_VERSION"
        Cache(File(directory, "backend.properties"), key).apply { load(::lastExit) }
    }
    private val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

    /** Models whose file was checked since the app started. */
    private val verified = mutableSetOf<VocalModelKind>()

    /** Times seen while songs played that were worse than the kept ones, as on a hot phone. */
    private val observed = mutableMapOf<VocalModelKind, VocalMeasurement>()

    private fun npuDevices() = environment.epDevices.filter {
        it.epName == QNN_PROVIDER && it.device.type == OrtHardwareDevice.OrtHardwareDeviceType.NPU
    }

    /** How the app ended last time; a crash when Android cannot tell. */
    private fun lastExit(): VocalExit {
        if (Build.VERSION.SDK_INT < 30) return VocalExit.BACKEND
        val manager = context.getSystemService(ActivityManager::class.java) ?: return VocalExit.BACKEND
        val exit = manager.getHistoricalProcessExitReasons(context.packageName, 0, 8)
            .firstOrNull { it.processName == context.packageName } ?: return VocalExit.BACKEND
        return when (exit.reason) {
            ApplicationExitInfo.REASON_CRASH_NATIVE -> VocalExit.BACKEND
            ApplicationExitInfo.REASON_SIGNALED ->
                if (AppCrashReporter.isUnexpectedExit(exit.reason, exit.status)) VocalExit.BACKEND else VocalExit.OTHER
            ApplicationExitInfo.REASON_LOW_MEMORY ->
                if (exit.importance <= ActivityManager.RunningAppProcessInfo.IMPORTANCE_VISIBLE) VocalExit.BACKEND
                else VocalExit.MEMORY
            ApplicationExitInfo.REASON_USER_REQUESTED,
            ApplicationExitInfo.REASON_USER_STOPPED,
            ApplicationExitInfo.REASON_EXIT_SELF,
            -> VocalExit.CLOSED
            else -> VocalExit.OTHER
        }
    }

    /** Backends left out since the app started, because memory was short. */
    private val short = mutableSetOf<String>()

    /** Whether there is room to test [backend]; notes it when there is not. */
    private fun fits(kind: VocalModelKind, backend: VocalBackend): Boolean {
        val manager = context.getSystemService(ActivityManager::class.java) ?: return true
        val free = ActivityManager.MemoryInfo().also(manager::getMemoryInfo).availMem shr 20
        val needed = vocalMemoryMb(kind, backend, compiles = !compiled(kind))
        if (free >= needed) return true
        Log.i(TAG, "Vocal probe ${kind.id} ${backend.id} left out: it needs $needed MB and $free MB are free")
        synchronized(this) {
            short += entry(kind, backend)
            cache.strike(entry(kind, backend), VocalExit.OTHER.strikes)
        }
        return false
    }

    /** [kind]'s times, with the backends memory is too short for now refused. */
    private fun known(kind: VocalModelKind, threads: Int): Map<VocalBackend, Long> =
        VocalBackend.entries.filter { entry(kind, it) in short }.associateWith { VOCAL_REFUSED } +
            cache.times(kind, threads)

    @Synchronized
    fun plan(tuning: VocalTuning): VocalPlan {
        val threads = tuning.threads(cores)
        val kinds = tuning.model?.let(::listOf) ?: VocalModelKind.entries
        return planVocalModel(tuning.budgetMs, kinds) { kind ->
            observed[kind].takeIf { tuning.model == null }
                ?: bestBackend(tuning.processor, available, known(kind, threads))
        }
    }

    /** The times of [kind]'s backends, [VOCAL_REFUSED] for those that failed, for the settings. */
    @Synchronized
    fun times(kind: VocalModelKind, tuning: VocalTuning): Map<VocalBackend, Long> =
        known(kind, tuning.threads(cores))

    /** Uses [measurement] for [kind] until [forgetObserved]; false when one is already in use. */
    @Synchronized
    fun observe(kind: VocalModelKind, measurement: VocalMeasurement): Boolean =
        if (kind in observed) false else true.also { observed[kind] = measurement }

    @Synchronized
    fun forgetObserved() = observed.clear()

    /** Drops every time and refusal, so the next [plan] measures again. */
    @Synchronized
    fun forgetMeasurements() {
        observed.clear()
        short.clear()
        cache.results.clear()
        cache.strikes.clear()
        cache.save()
    }

    /** Stops using [backend] for [kind] until the phone is tested again. */
    @Synchronized
    fun refuse(kind: VocalModelKind, backend: VocalBackend) = cache.keep(kind, backend, 0, VOCAL_REFUSED)

    fun installed(kind: VocalModelKind) = File(directory, kind.fileName).length() == kind.bytes

    /**
     * Makes sure [kind]'s file is here and intact, downloading it when it is
     * not. [progress] receives the download fraction. Not for the thread that
     * separates.
     */
    fun fetch(kind: VocalModelKind, progress: (Float) -> Unit) {
        if (kind in verified) return
        if (!directory.isDirectory && !directory.mkdirs()) throw IOException("Cannot create $directory")
        val model = File(directory, kind.fileName)
        if (installed(kind) && FileInputStream(model).use { digest(kind, it, null, null) } == kind.sha256) {
            verified += kind
            return
        }
        var lastError: IOException? = null
        for (url in kind.urls) {
            val temporary = File(directory, "${kind.fileName}.download")
            try {
                download(kind, url, temporary, progress)
                if (!temporary.renameTo(model)) throw IOException("Could not install the vocal model")
                val name = kind.fileName.removeSuffix(".onnx")
                directory.listFiles { other -> other.name.startsWith("$name.enn") }?.forEach { it.delete() }
                verified += kind
                return
            } catch (error: InterruptedIOException) {
                throw error
            } catch (error: IOException) {
                Log.w(TAG, "Vocal model download from $url failed", error)
                lastError = error
            } finally {
                temporary.delete()
            }
        }
        throw lastError ?: IOException("Vocal model download failed")
    }

    /** Opens [kind] on [backend], or on the CPU when an accelerator refuses. */
    fun open(kind: VocalModelKind, backend: VocalBackend, tuning: VocalTuning, onDemoted: () -> Unit): VocalModel {
        val threads = tuning.threads(cores)
        fun on(chosen: VocalBackend) =
            VocalModel(kind, threads, this, environment, guardedOpen(kind, chosen, threads), chosen, onDemoted)
        return try {
            on(backend)
        } catch (error: Exception) {
            if (!backend.accelerator) throw error
            Log.w(TAG, "Vocal backend ${backend.id} failed to open", error)
            refuse(kind, backend)
            on(VocalBackend.CPU)
        }.also { Log.i(TAG, "Vocal model ${kind.id} ready on ${it.backend.id}, $threads threads") }
    }

    private fun guardedOpen(kind: VocalModelKind, backend: VocalBackend, threads: Int): OrtSession {
        if (!backend.accelerator) return openSession(kind, backend, threads)
        markPending(kind, backend)
        try {
            return openSession(kind, backend, threads)
        } finally {
            markPending(null, null)
        }
    }

    @Synchronized
    private fun markPending(kind: VocalModelKind?, backend: VocalBackend?) {
        cache.pending = if (kind == null || backend == null) null else entry(kind, backend)
        cache.save()
    }

    /**
     * Times [kind]'s backends on a test window and keeps the times. Stops at
     * one fast enough unless [thorough]. Runs where songs are separated.
     */
    fun calibrate(kind: VocalModelKind, tuning: VocalTuning, thorough: Boolean) {
        val threads = tuning.threads(cores)
        val probe = calibrationTensor(kind)
        val reference = FloatArray(probe.size)
        val candidate = FloatArray(probe.size)
        val inBuffer = tensorBuffer(kind)
        val outBuffer = tensorBuffer(kind)
        val swappedProbe = FloatArray(probe.size).also { swapLastAxes(probe, it, 4, kind.bins, VocalSpectrum.TIME_STEPS) }
        val swappedOut = FloatArray(probe.size)
        OnnxTensor.createTensor(environment, inBuffer, tensorShape(kind)).use { inTensor ->
            OnnxTensor.createTensor(environment, outBuffer, tensorShape(kind)).use { outTensor ->
            OnnxTensor.createTensor(environment, inBuffer, tensorShape(kind, swapped = true)).use { swappedInTensor ->
            OnnxTensor.createTensor(environment, outBuffer, tensorShape(kind, swapped = true)).use { swappedOutTensor ->
                fun time(backend: VocalBackend, into: FloatArray, runs: Int): Long =
                    openSession(kind, backend, threads).use { session ->
                        val swap = backend.swapsAxes
                        val inputs = mapOf(session.inputNames.single() to if (swap) swappedInTensor else inTensor)
                        val outputs = mapOf(session.outputNames.single() to if (swap) swappedOutTensor else outTensor)
                        var best = Long.MAX_VALUE
                        repeat(runs) {
                            inBuffer.rewind()
                            inBuffer.put(if (swap) swappedProbe else probe)
                            val start = SystemClock.elapsedRealtime()
                            session.run(inputs, outputs).close()
                            best = minOf(best, SystemClock.elapsedRealtime() - start)
                        }
                        outBuffer.rewind()
                        if (swap) {
                            outBuffer.get(swappedOut)
                            swapLastAxes(swappedOut, into, 4, VocalSpectrum.TIME_STEPS, kind.bins)
                        } else {
                            outBuffer.get(into)
                        }
                        best
                    }

                // One CPU run is enough to see whether it keeps up; it also
                // gives the reference output the others must match.
                val cpu = time(VocalBackend.CPU, reference, 1)
                Log.i(TAG, "Vocal probe ${kind.id} cpu: $cpu ms on $threads threads")
                keep(kind, VocalBackend.CPU, threads, cpu)
                val chosen = tuning.processor == VocalProcessor.NPU || tuning.processor == VocalProcessor.GPU
                for (backend in vocalCandidates(if (thorough) VocalProcessor.AUTO else tuning.processor, available)) {
                    val times = synchronized(this) { known(kind, threads) }
                    if (backend in times) continue
                    val best = bestBackend(tuning.processor, available, times)
                    // Another way to use the CPU says nothing more once an accelerator is better.
                    if (backend == VocalBackend.XNNPACK && best?.backend?.accelerator == true && best.costMs <= tuning.budgetMs) continue
                    val enough = if (best?.backend?.accelerator == true) ACCELERATOR_ENOUGH_MS else CPU_ENOUGH_MS
                    if (!thorough && best != null && best.costMs <= minOf(enough, tuning.budgetMs) &&
                        (!chosen || best.backend in tuning.processor.backends)
                    ) break
                    if (Thread.currentThread().isInterrupted) throw InterruptedIOException()
                    if (!fits(kind, backend)) continue
                    if (backend.accelerator) markPending(kind, backend)
                    var wall = VOCAL_REFUSED
                    try {
                        val measured = time(backend, candidate, 2)
                        val (cosine, relative) = compare(reference, candidate)
                        Log.i(TAG, "Vocal probe ${kind.id} ${backend.id}: $measured ms, cosine $cosine, rms error $relative")
                        if (backend == VocalBackend.QNN && relative == 0.0) {
                            // Float16 on the NPU never matches the CPU exactly: the model ran on the CPU.
                            Log.i(TAG, "Vocal probe qnn-npu ran nothing on the NPU")
                            deleteCompiled(kind)
                        } else if (cosine >= MIN_COSINE && relative <= MAX_RELATIVE_RMS) {
                            wall = measured
                        }
                    } catch (error: Exception) {
                        Log.i(TAG, "Vocal probe ${kind.id} ${backend.id} failed: ${error.message}")
                    } finally {
                        if (backend.accelerator) markPending(null, null)
                    }
                    keep(kind, backend, threads, wall)
                }
            }
            }
            }
        }
    }

    /** Times [kind] on the CPU with [threads], unless it was before. */
    fun timeThreads(kind: VocalModelKind, threads: Int): Long {
        synchronized(this) { cache.times(kind, threads)[VocalBackend.CPU] }?.let { return it }
        val buffer = tensorBuffer(kind)
        buffer.put(calibrationTensor(kind))
        buffer.rewind()
        val wall = OnnxTensor.createTensor(environment, buffer, tensorShape(kind)).use { input ->
            openSession(kind, VocalBackend.CPU, threads).use { session ->
                val start = SystemClock.elapsedRealtime()
                session.run(mapOf(session.inputNames.single() to input)).close()
                SystemClock.elapsedRealtime() - start
            }
        }
        Log.i(TAG, "Vocal probe ${kind.id} cpu: $wall ms on $threads threads")
        keep(kind, VocalBackend.CPU, threads, wall)
        return wall
    }

    @Synchronized
    private fun keep(kind: VocalModelKind, backend: VocalBackend, threads: Int, wallMs: Long) =
        cache.keep(kind, backend, threads, wallMs)

    /** The model compiled for this phone's NPU, kept beside the model. */
    private fun compiledFile(kind: VocalModelKind) =
        File(directory, "${kind.fileName.removeSuffix(".onnx")}.qnn$QNN_CONTEXT_VERSION.onnx")

    /** Written last, so a compilation that was cut short is not used. */
    private fun compiledMark(kind: VocalModelKind) = File(compiledFile(kind).path + ".done")

    private fun compiled(kind: VocalModelKind) = compiledFile(kind).isFile && compiledMark(kind).isFile

    /** [kind] rewritten for Samsung's NPU ([VocalEnnModel]), made the first time and kept beside the model. */
    private fun ennModel(kind: VocalModelKind, model: File): File {
        val name = kind.fileName.removeSuffix(".onnx")
        val file = File(directory, "$name.enn${VocalEnnModel.VERSION}.onnx")
        if (file.isFile) return file
        directory.listFiles { other -> other.name.startsWith("$name.enn") }?.forEach { it.delete() }
        val start = SystemClock.elapsedRealtime()
        val done = try {
            VocalEnnModel.rewrite(model, file)
        } catch (error: OutOfMemoryError) {
            throw IOException("Not enough memory to rewrite the vocal model ${kind.id}", error)
        }
        if (!done) throw IOException("The vocal model ${kind.id} does not fit the NNAPI NPU")
        Log.i(TAG, "Rewrote the vocal model ${kind.id} for the NNAPI NPU in ${SystemClock.elapsedRealtime() - start} ms")
        return file
    }

    /** Deletes [kind]'s compiled files, those of earlier versions too. */
    private fun deleteCompiled(kind: VocalModelKind) {
        val prefix = kind.fileName.removeSuffix(".onnx") + ".qnn"
        directory.listFiles { file -> file.name.startsWith(prefix) }?.forEach { it.delete() }
    }

    /**
     * Opens [kind] on [backend]. The NPU compiles the model for this phone
     * the first time, which takes a while, and keeps the result beside the
     * model; a kept result that no longer loads (a new runtime or system) is
     * compiled again.
     */
    fun openSession(kind: VocalModelKind, backend: VocalBackend, threads: Int): OrtSession {
        val model = File(directory, kind.fileName)
        if (backend == VocalBackend.NNAPI) return createSession(kind, ennModel(kind, model), backend, threads, emptyMap())
        if (backend != VocalBackend.QNN) return createSession(kind, model, backend, threads, emptyMap())
        val compiled = compiledFile(kind)
        if (compiled(kind)) {
            try {
                return createSession(kind, compiled, backend, threads, emptyMap())
            } catch (error: Exception) {
                Log.w(TAG, "The compiled NPU model did not load; compiling again", error)
            }
        }
        deleteCompiled(kind)
        val start = SystemClock.elapsedRealtime()
        return createSession(
            kind,
            model,
            backend,
            threads,
            mapOf(
                "ep.context_enable" to "1",
                "ep.context_file_path" to compiled.absolutePath,
                // Beside the model file, not in it: running then takes half the memory.
                "ep.context_embed_mode" to "0",
            ),
        ).also {
            compiledMark(kind).createNewFile()
            Log.i(TAG, "Compiled the vocal model for the NPU in ${SystemClock.elapsedRealtime() - start} ms")
        }
    }

    private fun createSession(
        kind: VocalModelKind,
        model: File,
        backend: VocalBackend,
        threads: Int,
        config: Map<String, String>,
    ): OrtSession {
        OrtSession.SessionOptions().use { options ->
            for ((key, value) in config) options.addConfigEntry(key, value)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            options.setSymbolicDimensionValue("batch_size", 1)
            options.setInterOpNumThreads(1)
            options.setMemoryPatternOptimization(false)
            options.addConfigEntry("session.intra_op.allow_spinning", "0")
            options.addConfigEntry("session.set_denormal_as_zero", "1")
            when (backend) {
                VocalBackend.CPU -> options.setIntraOpNumThreads(threads)
                VocalBackend.XNNPACK -> {
                    // XNNPACK runs its own pool; ONNX Runtime's stays at one thread.
                    options.setIntraOpNumThreads(1)
                    options.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                }
                VocalBackend.WEBGPU -> {
                    options.setIntraOpNumThreads(1)
                    options.setCPUArenaAllocator(false)
                    options.addWebGPU(mapOf("powerPreference" to "low-power", "preferredLayout" to "NHWC"))
                }
                VocalBackend.NNAPI -> {
                    options.setIntraOpNumThreads(2)
                    options.setSymbolicDimensionValue("batch_size", 1)
                    // Samsung's ENN driver (Exynos) refuses the NHWC layout ONNX Runtime
                    // builds by default; in NCHW it takes the whole model on the NPU.
                    options.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.USE_NCHW, NNAPIFlags.CPU_DISABLED))
                }
                VocalBackend.QNN -> {
                    options.setIntraOpNumThreads(2)
                    options.addExecutionProvider(
                        npuDevices(),
                        mapOf(
                            "backend_type" to "htp",
                            // The model is float32; the NPU runs it in float16.
                            "enable_htp_fp16_precision" to "1",
                            "htp_performance_mode" to "sustained_high_performance",
                            "htp_graph_finalization_optimization_mode" to "3",
                        ),
                    )
                }
            }
            val session = environment.createSession(model.absolutePath, options)
            try {
                checkTensor(kind, session.inputInfo.values.single().info, backend.swapsAxes)
                checkTensor(kind, session.outputInfo.values.single().info, backend.swapsAxes)
            } catch (error: Exception) {
                session.closeQuietly()
                throw error
            }
            return session
        }
    }

    private fun checkTensor(kind: VocalModelKind, info: Any, swapped: Boolean) {
        if (info !is TensorInfo || info.type != OnnxJavaType.FLOAT) throw IOException("Unexpected vocal model tensor")
        val shape = info.shape
        val expected = tensorShape(kind, swapped)
        if (shape.size != 4 || (1 until 4).any { shape[it] != expected[it] }) {
            throw IOException("Unexpected vocal model shape ${shape.joinToString()}")
        }
    }

    /** A few seconds of chords and noise in the model's spectrum, for timing and output checks. */
    private fun calibrationTensor(kind: VocalModelKind): FloatArray {
        val frames = VocalSpectrum.FRAMES
        val stereo = FloatArray(frames * 2)
        var noise = 0x2545F491
        for (frame in 0 until frames) {
            val t = frame / VocalSpectrum.MODEL_RATE.toDouble()
            noise = noise xor (noise shl 13)
            noise = noise xor (noise ushr 17)
            noise = noise xor (noise shl 5)
            val n = (noise and 0xffff) / 65536f - 0.5f
            val voice = 0.25 * sin(2 * PI * 220 * t) * (0.6 + 0.4 * sin(2 * PI * 5 * t))
            val chord = 0.15 * (sin(2 * PI * 110 * t) + sin(2 * PI * 330 * t) + sin(2 * PI * 554 * t))
            stereo[2 * frame] = (voice + chord).toFloat() + 0.02f * n
            stereo[2 * frame + 1] = (voice + 0.8 * chord).toFloat() - 0.02f * n
        }
        val spectrum = VocalSpectrum(kind.fftSize, kind.bins)
        return FloatArray(spectrum.tensorSize).also { spectrum.forward(stereo, it) }
    }

    /** Cosine similarity and relative RMS error of [candidate] against [reference]. */
    private fun compare(reference: FloatArray, candidate: FloatArray): Pair<Double, Double> {
        var dot = 0.0
        var refPower = 0.0
        var candPower = 0.0
        var errPower = 0.0
        for (i in reference.indices) {
            val r = reference[i].toDouble()
            val c = candidate[i].toDouble()
            if (!c.isFinite()) return 0.0 to Double.POSITIVE_INFINITY
            dot += r * c
            refPower += r * r
            candPower += c * c
            errPower += (r - c) * (r - c)
        }
        if (refPower <= 0.0 || candPower <= 0.0) return 0.0 to Double.POSITIVE_INFINITY
        return dot / sqrt(refPower * candPower) to sqrt(errPower / refPower)
    }

    private fun download(kind: VocalModelKind, address: String, target: File, progress: (Float) -> Unit) {
        var url = URI(address).toURL()
        repeat(6) {
            val connection = url.openConnection() as HttpURLConnection
            connection.connectTimeout = 15_000
            connection.readTimeout = 30_000
            connection.instanceFollowRedirects = false
            connection.setRequestProperty("Accept-Encoding", "identity")
            try {
                when (val code = connection.responseCode) {
                    HttpURLConnection.HTTP_OK -> {
                        connection.inputStream.use { input ->
                            FileOutputStream(target).use { output ->
                                val hash = digest(kind, input, output, progress)
                                output.fd.sync()
                                if (target.length() != kind.bytes || hash != kind.sha256) {
                                    throw IOException("The vocal model failed its size or SHA-256 check")
                                }
                            }
                        }
                        return
                    }
                    301, 302, 303, 307, 308 -> {
                        val location = connection.getHeaderField("Location")
                            ?: throw IOException("Redirect without a location")
                        val next = url.toURI().resolve(location).toURL()
                        val host = next.host.lowercase()
                        if (next.protocol != "https" || next.userInfo != null ||
                            DOWNLOAD_HOSTS.none { if (it.startsWith('.')) host.endsWith(it) else host == it }
                        ) throw IOException("Unexpected vocal model redirect to $host")
                        url = next
                    }
                    else -> throw IOException("Vocal model download failed with HTTP $code")
                }
            } finally {
                connection.disconnect()
            }
        }
        throw IOException("Too many redirects for the vocal model")
    }

    /** SHA-256 of [input] in hex, copying it to [copy] when given. */
    private fun digest(kind: VocalModelKind, input: InputStream, copy: FileOutputStream?, progress: ((Float) -> Unit)?): String {
        val sha = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        var total = 0L
        while (true) {
            if (Thread.currentThread().isInterrupted) throw InterruptedIOException("Vocal model preparation stopped")
            val count = input.read(buffer)
            if (count < 0) break
            total += count
            if (total > kind.bytes) throw IOException("The vocal model is larger than expected")
            sha.update(buffer, 0, count)
            copy?.write(buffer, 0, count)
            progress?.invoke(total / kind.bytes.toFloat())
        }
        return sha.digest().joinToString("") { "%02x".format(it) }
    }

    /** Persists the measured times, refusals included. */
    private class Cache(private val file: File, private val key: String) {
        /** Milliseconds by model and backend, and by thread count on the CPU. */
        val results = mutableMapOf<String, Long>()
        var pending: String? = null

        /** What speaks against a backend so far; see [VocalExit]. */
        val strikes = mutableMapOf<String, Int>()

        /** Counts [strikes] against [entry], which is refused once it has too many. */
        fun strike(entry: String, strikes: Int) {
            val total = (this.strikes[entry] ?: 0) + strikes
            this.strikes[entry] = total
            if (total >= VOCAL_STRIKES_OUT) results[entry] = VOCAL_REFUSED
            save()
        }

        private fun name(kind: VocalModelKind, backend: VocalBackend, threads: Int) =
            entry(kind, backend) + if (backend.accelerator) "" else ".t$threads"

        fun times(kind: VocalModelKind, threads: Int): Map<VocalBackend, Long> = buildMap {
            for (backend in VocalBackend.entries) results[name(kind, backend, threads)]?.let { put(backend, it) }
        }

        fun keep(kind: VocalModelKind, backend: VocalBackend, threads: Int, wallMs: Long) {
            results[name(kind, backend, threads)] = wallMs
            strikes -= entry(kind, backend)
            save()
        }

        fun load(lastExit: () -> VocalExit) {
            if (!file.isFile) return
            val properties = Properties()
            try {
                FileInputStream(file).use(properties::load)
            } catch (error: IOException) {
                Log.w(TAG, "Could not read the vocal backend cache", error)
                return
            }
            if (properties.getProperty("key") != key) return
            for (name in properties.stringPropertyNames()) {
                val value = properties.getProperty(name)
                if (name.startsWith(RESULT)) results[name.removePrefix(RESULT)] = value.toLongOrNull() ?: continue
                if (name.startsWith(STRIKES)) strikes[name.removePrefix(STRIKES)] = value.toIntOrNull() ?: continue
            }
            // The process ended while this backend was opening or running a probe.
            val ended = properties.getProperty("pending") ?: return
            val exit = lastExit()
            strike(ended, exit.strikes)
            Log.w(TAG, "The app ended ($exit) while testing $ended; ${if (ended in results) "not using it" else "testing it again"}")
        }

        fun save() {
            val properties = Properties()
            properties["key"] = key
            for ((name, wallMs) in results) properties[RESULT + name] = wallMs.toString()
            for ((name, count) in strikes) properties[STRIKES + name] = count.toString()
            pending?.let { properties["pending"] = it }
            val temporary = File(file.parentFile, "${file.name}.tmp")
            try {
                FileOutputStream(temporary).use {
                    properties.store(it, "Mornye vocal separation backends")
                    it.fd.sync()
                }
                if (!temporary.renameTo(file)) throw IOException("rename failed")
            } catch (error: IOException) {
                Log.w(TAG, "Could not save the vocal backend cache", error)
                temporary.delete()
            }
        }
    }

    private companion object {
        const val TAG = "VocalSeparation"
        const val RESULT = "ms."
        const val STRIKES = "strikes."
        val DOWNLOAD_HOSTS = listOf(
            "github.com", ".githubusercontent.com", "huggingface.co", ".huggingface.co", ".hf.co",
        )

        /** Raised when the way backends are tried or chosen changes: every phone measures again. */
        const val POLICY_VERSION = 8

        /** Raised when the options the NPU model is compiled with change. */
        const val QNN_CONTEXT_VERSION = 6

        /** A CPU this fast needs no accelerator; a window plays for about 4.9 s. */
        const val CPU_ENOUGH_MS = 2_200L

        /** An accelerator this fast keeps well ahead, so probing stops. */
        const val ACCELERATOR_ENOUGH_MS = 3_000L

        /** Qualcomm's plugin for ONNX Runtime, and the name it goes by. */
        const val QNN_LIBRARY = "libonnxruntime_providers_qnn.so"
        const val QNN_PROVIDER = "QNNExecutionProvider"
        const val MIN_COSINE = 0.995
        const val MAX_RELATIVE_RMS = 0.08

        fun entry(kind: VocalModelKind, backend: VocalBackend) = "${kind.id}:${backend.id}"
    }
}

/** The model's tensor: 4 planes of bins x time steps, or time steps x bins when [swapped]. */
private fun tensorShape(kind: VocalModelKind, swapped: Boolean = false) =
    if (swapped) longArrayOf(1, 4, VocalSpectrum.TIME_STEPS.toLong(), kind.bins.toLong())
    else longArrayOf(1, 4, kind.bins.toLong(), VocalSpectrum.TIME_STEPS.toLong())

/** The NNAPI NPU runs [VocalEnnModel]'s rewrite, whose last two axes are swapped. */
internal val VocalBackend.swapsAxes: Boolean get() = this == VocalBackend.NNAPI

private fun tensorBuffer(kind: VocalModelKind): FloatBuffer =
    ByteBuffer.allocateDirect(4 * kind.bins * VocalSpectrum.TIME_STEPS * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

private fun OrtSession.closeQuietly() {
    try {
        close()
    } catch (error: Exception) {
        Log.w("VocalSeparation", "Could not close a vocal model session", error)
    }
}
