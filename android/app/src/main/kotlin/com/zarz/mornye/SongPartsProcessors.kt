package com.zarz.mornye

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtEpDevice
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtHardwareDevice.OrtHardwareDeviceType
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.system.Os
import android.util.Log
import com.mornye.backend.PartsGraph
import com.mornye.backend.PartsProcessor
import com.mornye.backend.PartsRunner
import com.mornye.backend.PartsRuntime
import com.mornye.backend.setPartsRuntime
import com.sun.jna.Memory
import com.sun.jna.Pointer
import java.io.File
import java.nio.ByteOrder

/**
 * Takes songs apart on the neural processor of a Snapdragon, which stays
 * coolest, or on the graphics processor of any phone, see `parts_runner.rs`:
 * that side tests both against the main processor and goes on with that one
 * whenever something here fails. So nothing in here may throw, [Error]s of a
 * missing library included.
 *
 * Samsung's neural processor is left out: it refuses every transpose.
 *
 * [libraries] is the folder of the app's native libraries. [freeMemory] tells
 * how many bytes the phone can still give.
 */
internal class SongPartsProcessors(
    private val libraries: File,
    private val freeMemory: () -> Long,
) : PartsRuntime {
    private val environment by lazy { OrtEnvironment.getEnvironment() }

    /** Qualcomm's neural processor. Apps reach it from Android 12 on. */
    private val neural: OrtEpDevice? by lazy {
        quietly(null) {
            val provider = File(libraries, "libonnxruntime_providers_qnn.so")
            if (Build.VERSION.SDK_INT < 31 || !provider.isFile) return@quietly null
            // Where the processor finds its own half of the runtime.
            Os.setenv("ADSP_LIBRARY_PATH", "$libraries;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp", true)
            environment.registerExecutionProviderLibrary(QNN, provider.path)
            environment.epDevices.find { it.epName == QNN && it.device.type == OrtHardwareDeviceType.NPU }
        }
    }

    /** None while the memory is short, so that a later song can try again. */
    override fun processors(): List<PartsProcessor> = quietly(emptyList()) {
        val free = freeMemory()
        val versions = "ONNX Runtime ${environment.version}, ${Build.FINGERPRINT}"
        buildList {
            if (free >= NEURAL_BYTES && neural != null) {
                add(PartsProcessor("NPU, QNN ${neural?.epMetadata?.get("version")}, $versions", PartsGraph.STAGES))
            }
            if (free >= GRAPHICS_BYTES && OrtProvider.WEBGPU in OrtEnvironment.getAvailableProviders()) {
                add(PartsProcessor("GPU, $versions", PartsGraph.HALF))
            }
        }
    }

    override fun open(processor: PartsProcessor, graph: String): PartsRunner? = quietly(null) {
        val start = SystemClock.elapsedRealtime()
        val sessions = when (processor.graph) {
            PartsGraph.STAGES -> openStages(processor.name, graph)
            else -> listOf(openGraphics(graph))
        }
        val name = processor.name.substringBefore(',')
        Log.i(TAG, "Opened the $name in ${SystemClock.elapsedRealtime() - start} ms")
        Runner(name, sessions)
    }

    private fun options() = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setInterOpNumThreads(1)
        setIntraOpNumThreads(1)
        setMemoryPatternOptimization(false)
        setCPUArenaAllocator(false)
        addConfigEntry("session.intra_op.allow_spinning", "0")
        addConfigEntry("session.set_denormal_as_zero", "1")
    }

    private fun openGraphics(graph: String): OrtSession = options().use {
        it.addWebGPU(mapOf("powerPreference" to "low-power"))
        environment.createSession(graph, it)
    }

    /**
     * The stages that start with [graph], as the neural processor [name]
     * compiled them: that takes 20 seconds, so they are kept beside the graphs.
     */
    private fun openStages(name: String, graph: String): List<OrtSession> {
        // Written last, so stages that were cut short are not used.
        val mark = File("$graph.compiled")
        if (mark.isFile && mark.readText() == name) {
            try {
                return openCompiled(graph)
            } catch (error: OrtException) {
                Log.w(TAG, "The kept stages do not open, compiling them again", error)
            }
        }
        mark.delete()
        val start = SystemClock.elapsedRealtime()
        for (stage in STAGES) {
            val compiled = File(compiled(graph, stage))
            val old = compiled.name.removeSuffix(".onnx")
            compiled.parentFile?.listFiles { file -> file.name.startsWith(old) }?.forEach(File::delete)
            // One at a time: together they need twice the memory.
            createNeural("$graph.$stage.onnx") {
                addConfigEntry("ep.context_enable", "1")
                addConfigEntry("ep.context_file_path", compiled.path)
                // Beside the file, not in it: opening it takes less memory.
                addConfigEntry("ep.context_embed_mode", "0")
            }.close()
        }
        Log.i(TAG, "Compiled the stages in ${SystemClock.elapsedRealtime() - start} ms")
        return openCompiled(graph).also { mark.writeText(name) }
    }

    private fun compiled(graph: String, stage: String) = "$graph.$stage.compiled.onnx"

    private fun openCompiled(graph: String): List<OrtSession> {
        val opened = ArrayList<OrtSession>(STAGES.size)
        try {
            return STAGES.mapTo(opened) { createNeural(compiled(graph, it)) }
        } catch (error: Throwable) {
            opened.forEach(OrtSession::close)
            throw error
        }
    }

    private fun createNeural(path: String, more: OrtSession.SessionOptions.() -> Unit = {}): OrtSession =
        options().use {
            // All of it or nothing: the main processor has a better engine.
            it.addConfigEntry("session.disable_cpu_ep_fallback", "1")
            it.more()
            val settings = mapOf(
                "backend_type" to "htp",
                "enable_htp_fp16_precision" to "1",
                "htp_graph_finalization_optimization_mode" to "1",
                // Cooler, and only a seventh slower than the fastest mode.
                "htp_performance_mode" to "power_saver",
            )
            it.addExecutionProvider(listOf(neural), settings)
            environment.createSession(path, it)
        }

    /** Runs [sessions] in a row. They hand their numbers on by name. */
    private inner class Runner(private val name: String, private val sessions: List<OrtSession>) : PartsRunner {
        private val inputs = sessions.map { tensors(it.inputInfo) }
        private val outputs = sessions.map { tensors(it.outputInfo) }

        /** What goes from one session to another, and the memory it is in. */
        private val between = HashMap<String, Pair<OnnxTensor, Memory>>()
        private var pieces = 0
        private var milliseconds = 0L

        init {
            for ((name, info) in outputs.flatMap { it.entries }.map { it.key to it.value }) {
                if (name in OUTPUTS) continue
                val memory = Memory(size(info))
                between[name] = tensor(info, memory) to memory
            }
        }

        private fun tensors(nodes: Map<String, NodeInfo>) = nodes.mapValues { it.value.info as TensorInfo }

        private fun size(info: TensorInfo) = info.type.size * info.shape.reduce(Long::times)

        private fun tensor(info: TensorInfo, memory: Pointer): OnnxTensor {
            val bytes = memory.getByteBuffer(0, size(info)).order(ByteOrder.nativeOrder())
            return OnnxTensor.createTensor(environment, bytes, info.shape, info.type)
        }

        override fun run(spectrum: ULong, sound: ULong, spectrumOut: ULong, soundOut: ULong): Boolean = quietly(false) {
            val start = SystemClock.elapsedRealtime()
            val addresses = mapOf(
                "spectrum" to spectrum,
                "sound" to sound,
                "spectrum_out" to spectrumOut,
                "sound_out" to soundOut,
            )
            val held = ArrayList<OnnxTensor>(addresses.size)
            fun find(tensors: Map<String, TensorInfo>) = tensors.mapValues { (name, info) ->
                between[name]?.first
                    ?: tensor(info, Pointer(addresses.getValue(name).toLong())).also(held::add)
            }
            try {
                sessions.forEachIndexed { at, session ->
                    session.run(find(inputs[at]), find(outputs[at])).close()
                }
            } finally {
                held.forEach(OnnxTensor::close)
            }
            pieces++
            milliseconds += SystemClock.elapsedRealtime() - start
            true
        }

        override fun finish() = quietly(Unit) {
            if (pieces > 0) Log.i(TAG, "The $name took ${milliseconds / pieces} ms for each of $pieces pieces")
            sessions.forEach(OrtSession::close)
            for ((tensor, memory) in between.values) {
                tensor.close()
                memory.close()
            }
        }
    }

    private inline fun <T> quietly(otherwise: T, block: () -> T): T = try {
        block()
    } catch (error: Throwable) {
        Log.w(TAG, "The song goes on without this processor", error)
        otherwise
    }

    companion object {
        private const val TAG = "SongPartsProcessors"

        private const val QNN = "QNNExecutionProvider"

        /** In the order they run, as [PartsGraph.STAGES] says. */
        private val STAGES = listOf("spectrum_in", "sound_in", "listen", "spectrum_out", "sound_out")

        /** What the whole network gives; all else stays between the stages. */
        private val OUTPUTS = setOf("spectrum_out", "sound_out")

        /**
         * The network takes 1.2 GB on the graphics processor and 0.8 GB on the
         * neural one. The rest stays free for the phone, which otherwise stops
         * other apps and then this one, as it did with 1.5 GB for the first.
         */
        private const val GRAPHICS_BYTES = 2_500_000_000L
        private const val NEURAL_BYTES = 2_000_000_000L

        private var offered = false

        /** Before the core is first asked about song parts, not at every start of the app. */
        @Synchronized
        fun offer(context: Context) {
            if (offered) return
            offered = true
            val memory = context.applicationContext.getSystemService(ActivityManager::class.java)
            val libraries = File(context.applicationInfo.nativeLibraryDir)
            setPartsRuntime(
                SongPartsProcessors(libraries) {
                    ActivityManager.MemoryInfo().also(memory::getMemoryInfo).availMem
                },
            )
        }
    }
}
