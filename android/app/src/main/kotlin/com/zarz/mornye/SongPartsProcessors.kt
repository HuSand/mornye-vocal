package com.zarz.mornye

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.util.Log
import com.mornye.backend.PartsProcessor
import com.mornye.backend.PartsRunner
import com.mornye.backend.PartsRuntime
import com.mornye.backend.setPartsRuntime
import com.sun.jna.Pointer
import java.nio.ByteOrder

/**
 * Takes songs apart on the graphics processor of any phone, see
 * `parts_runner.rs`: that side tests it against the main processor and goes
 * on with that one whenever something here fails. So nothing in here may
 * throw, [Error]s of a missing library included.
 *
 * The neural processors are left out. Qualcomm's compiler fails on the whole
 * network, and its slowest layer alone takes longer there than all of it on
 * the graphics processor. Samsung's refuses every transpose.
 *
 * [freeMemory] tells how many bytes the phone can still give.
 */
internal class SongPartsProcessors(private val freeMemory: () -> Long) : PartsRuntime {
    private val environment by lazy { OrtEnvironment.getEnvironment() }

    /** None while the memory is short, so that a later song can try again. */
    override fun processors(): List<PartsProcessor> = quietly(emptyList()) {
        if (freeMemory() < NEEDED_BYTES || OrtProvider.WEBGPU !in OrtEnvironment.getAvailableProviders()) {
            return@quietly emptyList()
        }
        listOf(PartsProcessor("GPU, ONNX Runtime ${environment.version}, ${Build.FINGERPRINT}", true))
    }

    override fun open(processor: PartsProcessor, graph: String): PartsRunner? = quietly(null) {
        val start = SystemClock.elapsedRealtime()
        val session = create(graph)
        Log.i(TAG, "Opened ${processor.name.substringBefore(',')} in ${SystemClock.elapsedRealtime() - start} ms")
        Runner(session)
    }

    private fun create(graph: String): OrtSession = OrtSession.SessionOptions().use { options ->
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        options.setInterOpNumThreads(1)
        options.setIntraOpNumThreads(1)
        options.setMemoryPatternOptimization(false)
        options.setCPUArenaAllocator(false)
        options.addConfigEntry("session.intra_op.allow_spinning", "0")
        options.addConfigEntry("session.set_denormal_as_zero", "1")
        options.addWebGPU(mapOf("powerPreference" to "low-power"))
        environment.createSession(graph, options)
    }

    private inner class Runner(private val session: OrtSession) : PartsRunner {
        override fun run(spectrum: ULong, sound: ULong, spectrumOut: ULong, soundOut: ULong): Boolean = quietly(false) {
            val held = ArrayList<OnnxTensor>(4)
            fun tensor(address: ULong, vararg shape: Long): OnnxTensor {
                val bytes = Float.SIZE_BYTES * shape.reduce(Long::times)
                val floats = Pointer(address.toLong()).getByteBuffer(0, bytes).order(ByteOrder.nativeOrder()).asFloatBuffer()
                return OnnxTensor.createTensor(environment, floats, shape).also(held::add)
            }
            try {
                val inputs = mapOf(
                    "spectrum" to tensor(spectrum, 1, 4, 2048, 336),
                    "sound" to tensor(sound, 1, 2, 1, 343_980),
                )
                val outputs = mapOf(
                    "spectrum_out" to tensor(spectrumOut, 1, 16, 2048, 336),
                    "sound_out" to tensor(soundOut, 1, 8, 1, 343_980),
                )
                session.run(inputs, outputs).close()
                true
            } finally {
                held.forEach(OnnxTensor::close)
            }
        }

        override fun finish() = quietly(Unit) { session.close() }
    }

    private inline fun <T> quietly(otherwise: T, block: () -> T): T = try {
        block()
    } catch (error: Throwable) {
        Log.w(TAG, "The song goes on without this processor", error)
        otherwise
    }

    companion object {
        private const val TAG = "SongPartsProcessors"

        /**
         * The network takes 1.2 GB. The rest stays free for the phone, which
         * otherwise stops other apps and then this one, as it did with 1.5 GB.
         */
        private const val NEEDED_BYTES = 2_500_000_000L

        private var offered = false

        /** Before the core is first asked about song parts, not at every start of the app. */
        @Synchronized
        fun offer(context: Context) {
            if (offered) return
            offered = true
            val memory = context.applicationContext.getSystemService(ActivityManager::class.java)
            setPartsRuntime(SongPartsProcessors { ActivityManager.MemoryInfo().also(memory::getMemoryInfo).availMem })
        }
    }
}
