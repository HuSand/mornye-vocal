package com.zarz.mornye

import android.annotation.SuppressLint
import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.os.SystemClock
import android.system.Os
import android.util.Log
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * App-wide state of on-device vocal separation: the model, the mix and
 * [VocalTuning] the user set and whether the playing song's PCM can be
 * separated. Every player's [VocalSeparationSink] reads it; Dart drives it
 * through [VocalSeparationChannel].
 *
 * Two background threads: [worker] runs the models, for songs and for the
 * tests that time them, and [setup] downloads them and decides which to use,
 * so a download never keeps a song waiting.
 */
// Holds the application context only.
@SuppressLint("StaticFieldLeak")
internal object VocalSeparation {
    private const val TAG = "VocalSeparation"
    private const val PREFERENCES = "vocal_separation"

    /** A mix held at zero this long stops the model until it moves again. */
    private const val IDLE_MS = 1_500L

    /** Windows ahead are separated again only by a model that needs less than a part in this many of their time. */
    private const val RENEW_SHARE = 4

    /** Rounds of opening and measuring before settling for the model that opened. */
    private const val MAX_ROUNDS = 8

    /** One background thread for the model, below the UI and audio threads. */
    val worker: ExecutorService = background("Mornye-VocalSeparation")
    private val setup: ExecutorService = background("Mornye-VocalSetup")
    private val main = Handler(Looper.getMainLooper())

    private lateinit var app: Context
    private val store by lazy { VocalModelStore(app) }

    @Volatile var model: VocalModel? = null
        private set

    /** The first model is being downloaded, timed or opened. */
    @Volatile var preparing = false
        private set

    /** The open model is being replaced or timed again; songs keep playing. */
    @Volatile private var adjusting = 0

    /** The download fraction, or null while nothing downloads. */
    @Volatile private var downloading: Float? = null

    @Volatile var error: String? = null
        private set

    /** The user's mix in -100..100: below zero removes vocals, above zero the accompaniment. */
    @Volatile var mix = 0
        private set

    @Volatile var tuning = VocalTuning()
        private set

    /** Whether [tuning] was set by the user or fitted to this phone, rather than left at the defaults. */
    @Volatile private var fitted = false

    /** Rises when windows already separated would sound different now; see [VocalStream]. */
    @Volatile private var revision = 0

    @Volatile private var zeroSinceMs = 0L

    /** Whether the last song format reached by a sink can be separated; null before any. */
    @Volatile var formatSupported: Boolean? = null

    /** Whether a sink is separating audio now. */
    @Volatile var active = false

    private fun background(name: String) = Executors.newSingleThreadExecutor { task ->
        Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND - 4)
            task.run()
        }, name)
    }

    /** Loads the saved tuning; call once before anything else, on the main thread. */
    fun attach(context: Context) {
        if (::app.isInitialized) return
        app = context.applicationContext
        val saved = app.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE).all
        // Settings from before the processor could be chosen fit another runtime.
        fitted = "processor" in saved
        if (fitted) tuning = VocalTuning.from(saved)
    }

    fun setMix(value: Int) {
        val clamped = value.coerceIn(-100, 100)
        val rested = idle()
        if (clamped == 0 && mix != 0) zeroSinceMs = SystemClock.elapsedRealtime()
        if (clamped != 0) zeroSinceMs = 0L
        // The cleanup works on the part that is kept.
        val turned = (clamped > 0) != (mix > 0) && tuning.cleanup > 0
        mix = clamped
        if (turned || (rested && clamped != 0)) renew()
    }

    /** The mix for [VocalStream]. */
    fun mixLevel(): Float = mix / 100f

    fun revision(): Int = revision

    /** Has the windows ahead separated again, when the model is fast enough to do so in time. */
    private fun renew() {
        val windowMs = model?.lastRunMs ?: return
        if (windowMs <= tuning.stepMs / RENEW_SHARE) synchronized(this) { revision++ }
    }

    /** Whether the worker may skip windows because the mix has rested at zero. */
    fun idle(): Boolean = mix == 0 && zeroSinceMs != 0L && SystemClock.elapsedRealtime() - zeroSinceMs >= IDLE_MS

    /** Separates one window with the current model; on [worker]. */
    fun separate(stereo: FloatArray, vocals: FloatArray) =
        checkNotNull(model) { "No vocal model" }.separate(stereo, vocals, tuning.cleanupAmount, keepVocals = mix > 0)

    /** The open model in one line, for the log. */
    fun describe(): String = model?.let { "${it.kind.id} on ${it.backend.id}, ${it.lastRunMs} ms per window" } ?: "no model"

    /** Saves [value]; a changed model, processor, budget or thread count looks for what fits it. */
    fun setTuning(value: VocalTuning) {
        val old = tuning
        if (value == old) return
        save(value)
        if (value.cleanup != old.cleanup) renew()
        if (model != null && (value.model != old.model || value.processor != old.processor ||
                value.budgetMs != old.budgetMs || value.cpuThreads != old.cpuThreads)
        ) {
            adjust({ store.forgetObserved() })
        }
    }

    private fun save(value: VocalTuning) {
        tuning = value
        fitted = true
        app.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE).edit().apply {
            for ((key, entry) in value.toMap()) when (entry) {
                is Boolean -> putBoolean(key, entry)
                is String -> putString(key, entry)
                else -> putInt(key, entry as Int)
            }
        }.apply()
        Log.i(TAG, "Vocal tuning: $value")
    }

    /**
     * Tests every processor of this phone again and sets the model, the
     * processor and the timing to what suits it; the cleanup, a matter of
     * taste, stays. [done] runs on the main thread when that is in use.
     */
    fun measureAgain(done: () -> Unit) {
        if (model == null) {
            done()
            return
        }
        adjust(
            first = {
                store.forgetMeasurements()
                save(VocalTuning(cleanup = tuning.cleanup))
            },
            thorough = true,
            then = { fitTuning() },
            done = done,
        )
    }

    /** Sets the CPU threads and the timing to the open model's test. On [setup]. */
    private fun fitTuning() {
        var current = model ?: return
        val cores = Runtime.getRuntime().availableProcessors()
        if (current.backend == VocalBackend.CPU) {
            val counts = listOf(current.threads, 2, 6, cores).filter { it <= cores }.distinct()
            onWorker {
                val times = counts.associateWith { store.timeThreads(current.kind, it) }
                // More threads must be clearly faster: they are taken from the rest of the app.
                val best = times.entries.sortedBy { it.key }.reduce { a, b -> if (b.value < a.value * 0.9) b else a }.key
                if (best != current.threads) save(tuning.copy(cpuThreads = best))
            }
            arrange(thorough = false)
            current = model ?: return
        }
        val windowMs = store.times(current.kind, tuning)[current.backend] ?: return
        save(tuning.fitted(windowMs))
        Log.i(TAG, "Vocal settings fitted to ${current.kind.id} on ${current.backend.id}, $windowMs ms per window")
    }

    /**
     * A song's vocals came too late. When the model has become slower than
     * its test, as on a hot phone, its real time decides from now on, which
     * may bring in the lighter model.
     */
    fun reportLate() {
        val current = model ?: return
        val recent = VocalMeasurement(current.backend, current.recentMs)
        // A model the user chose stays.
        if (tuning.model != null || recent.costMs <= tuning.budgetMs) return
        if (store.observe(current.kind, recent)) {
            Log.i(TAG, "Vocal model ${current.kind.id} now needs ${recent.wallMs} ms per window; looking for a better fit")
            adjust()
        }
    }

    private fun adjust(
        first: () -> Unit = {},
        thorough: Boolean = false,
        then: () -> Unit = {},
        done: () -> Unit = {},
    ) {
        synchronized(this) { adjusting++ }
        setup.execute {
            try {
                first()
                arrange(thorough)
                then()
            } catch (error: Throwable) {
                // The open model stays in use.
                Log.w(TAG, "Could not change the vocal model", error)
            } finally {
                synchronized(this) { adjusting-- }
                main.post(done)
            }
        }
    }

    /** Downloads, times and opens what the phone needs, once; [done] gets null or an error, on the main thread. */
    fun prepare(done: (String?) -> Unit) {
        if (model != null) {
            done(null)
            return
        }
        listeners += done
        if (preparing) return
        preparing = true
        error = null
        // The Hexagon NPU loads its half of QNN (the skeleton library) from
        // the app's native libraries, then from the system's DSP folders.
        val libraries = app.applicationInfo.nativeLibraryDir
        runCatching {
            Os.setenv("ADSP_LIBRARY_PATH", "$libraries;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp", true)
        }
        setup.execute {
            val failure = try {
                arrange(thorough = false)
                if (!fitted) fitTuning()
                null
            } catch (error: Throwable) {
                Log.w(TAG, "Could not prepare the vocal model", error)
                error.message ?: error.javaClass.simpleName
            }
            main.post {
                preparing = false
                error = failure
                val waiting = listeners.toList()
                listeners.clear()
                waiting.forEach { it(failure) }
            }
        }
    }

    /** Main thread only. */
    private val listeners = mutableListOf<(String?) -> Unit>()

    /** Follows [VocalModelStore.plan] until the model it names is open. On [setup]. */
    private fun arrange(thorough: Boolean) {
        repeat(MAX_ROUNDS) {
            val wanted = tuning
            when (val step = store.plan(wanted)) {
                is VocalPlan.Measure -> {
                    fetch(step.kind)
                    onWorker { store.calibrate(step.kind, wanted, thorough) }
                }
                is VocalPlan.Use -> {
                    val current = model
                    // Threads matter only to the CPU.
                    if (current != null && current.kind == step.kind && current.backend == step.backend &&
                        (current.backend.accelerator || current.threads == wanted.threads())
                    ) return
                    fetch(step.kind)
                    onWorker {
                        val next = store.open(step.kind, step.backend, wanted, onDemoted = { adjust() })
                        model?.close()
                        model = next
                        if (current != null) synchronized(this) { revision++ }
                    }
                }
            }
        }
        Log.w(TAG, "Vocal model choice did not settle; staying on ${describe()}")
    }

    private fun VocalTuning.threads() = threads(Runtime.getRuntime().availableProcessors())

    private fun fetch(kind: VocalModelKind) = try {
        store.fetch(kind) { downloading = it }
    } finally {
        downloading = null
    }

    /** Runs [task] on [worker] and waits, with its own error. */
    private fun onWorker(task: () -> Unit) {
        try {
            worker.submit(Runnable { task() }).get()
        } catch (error: ExecutionException) {
            throw error.cause ?: error
        }
    }

    fun state(): Map<String, Any?> {
        val ready = model
        val current = tuning
        return mapOf(
            "ready" to (ready != null),
            "installed" to VocalModelKind.entries.any(store::installed),
            "preparing" to preparing,
            "adjusting" to (adjusting > 0),
            "downloading" to downloading?.toDouble(),
            "error" to error,
            "mix" to mix,
            "formatSupported" to formatSupported,
            "active" to active,
            "backend" to ready?.backend?.id,
            "model" to ready?.kind?.id,
            "windowMs" to ready?.let { if (it.recentMs > 0) it.recentMs else it.lastRunMs },
            "stepMs" to current.stepMs,
            "processors" to if (ready == null) emptyList() else VocalProcessor.entries
                .filter { it == VocalProcessor.CPU || vocalCandidates(it, store.available).isNotEmpty() }.map { it.id },
            "times" to if (ready == null) emptyMap() else store.times(ready.kind, current).mapKeys { it.key.id },
            "cores" to Runtime.getRuntime().availableProcessors(),
            "tuning" to current.toMap(),
        )
    }
}
