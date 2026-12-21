package com.zarz.mornye

/** Where ONNX Runtime runs a vocal model. */
internal enum class VocalBackend(val id: String, val accelerator: Boolean) {
    CPU("cpu", false),
    XNNPACK("xnnpack", false),
    WEBGPU("webgpu-gpu", true),
    NNAPI("nnapi-npu", true),
    QNN("qnn-npu", true),
    ;

    companion object {
        fun fromId(id: String?) = entries.firstOrNull { it.id == id }
    }
}

/** Where the user wants the model to run. */
internal enum class VocalProcessor(val id: String, val backends: Set<VocalBackend>) {
    /** Whatever runs the model best. */
    AUTO("auto", VocalBackend.entries.toSet()),
    NPU("npu", setOf(VocalBackend.QNN, VocalBackend.NNAPI)),
    GPU("gpu", setOf(VocalBackend.WEBGPU)),
    CPU("cpu", setOf(VocalBackend.CPU, VocalBackend.XNNPACK)),
    ;

    companion object {
        fun fromId(id: String?) = entries.firstOrNull { it.id == id }
    }
}

/**
 * The two UVR MDX-Net models (by Anjok07 and aufr33 of Ultimate Vocal
 * Remover), best sounding first. Both see windows of [VocalSpectrum.FRAMES];
 * the parameters are UVR's own (`model_data.json`).
 */
internal enum class VocalModelKind(
    val id: String,
    val fileName: String,
    val bytes: Long,
    val sha256: String,
    /** Download addresses, tried in order; each is checked against [sha256]. */
    val urls: List<String>,
    val fftSize: Int,
    val bins: Int,
    /** UVR's level correction for the model's output. */
    val compensation: Float,
    /** Whether the model returns the accompaniment; otherwise it returns the vocals. */
    val instrumental: Boolean,
) {
    /** Inst HQ 4: the whole band up to 22 kHz, about 2.5 times the work of [LIGHT]. */
    QUALITY(
        id = "quality",
        fileName = "UVR-MDX-NET-Inst_HQ_4.onnx",
        bytes = 59_074_342L,
        sha256 = "3c4b5b9b05090fdf238f38ba5046813982d50e2a652e9cb3324ea79720c3c9c8",
        urls = listOf("$UVR_RELEASE/UVR-MDX-NET-Inst_HQ_4.onnx"),
        fftSize = 5120,
        bins = 2560,
        compensation = 1.019f,
        instrumental = true,
    ),

    /** The small vocal model, up to 14.7 kHz, for phones that cannot keep up with [QUALITY]. */
    LIGHT(
        id = "light",
        fileName = "UVR_MDXNET_3_9662.onnx",
        bytes = 29_704_436L,
        sha256 = "e02220e80d8253f4c2209f8924298b2b686bbdf2868b788ff5500fb9bd94aadc",
        urls = listOf("$UVR_RELEASE/UVR_MDXNET_3_9662.onnx"),
        fftSize = 6144,
        bins = 2048,
        compensation = 1.035f,
        instrumental = false,
    ),
    ;

    companion object {
        fun fromId(id: String?) = entries.firstOrNull { it.id == id }
    }
}

private const val UVR_RELEASE = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"

/** What the user can adjust to fit separation to their phone; the defaults suit most. */
internal data class VocalTuning(
    /** The model to use, or null for the best sounding one within [maxLoad]. */
    val model: VocalModelKind? = null,
    val processor: VocalProcessor = VocalProcessor.AUTO,
    /** The share of the song's time the phone may spend separating, in percent; for an automatic [model]. */
    val maxLoad: Int = 60,
    /** How long two windows overlap and fade into each other. Shorter is less work. */
    val overlapMs: Int = 1_000,
    /** Windows ready before playback starts, or resumes after it fell behind. */
    val ahead: Int = 1,
    /** Whether playback waits for late vocals instead of playing the original. */
    val hold: Boolean = true,
    /** CPU threads of the model; 0 picks them for the phone. */
    val cpuThreads: Int = 0,
    /** How hard [cleanResidue] takes the removed part's remains out, in percent. */
    val cleanup: Int = DEFAULT_CLEANUP,
) {
    /** Song time one window adds, and so the time the phone has for the next. */
    val stepMs: Long get() = WINDOW_MS - overlapMs

    /** The longest a window may take to stay within [maxLoad]. */
    val budgetMs: Long get() = stepMs * maxLoad / 100

    /** [cleanResidue]'s amount: 4 at most, gentler steps at the low end. */
    val cleanupAmount: Float get() = 4f * cleanup * cleanup / 10_000f

    fun threads(cores: Int): Int =
        if (cpuThreads == 0) cores.coerceIn(1, AUTO_THREADS) else cpuThreads.coerceIn(1, cores.coerceAtLeast(1))

    /**
     * Timing settings for a phone that needs [windowMs] per window: the
     * closer that is to the song's own pace, the more it prepares ahead and
     * the less work it repeats. One that cannot keep up plays on instead of
     * stopping over and over.
     */
    fun fitted(windowMs: Long): VocalTuning {
        val load = windowMs * 100 / (WINDOW_MS - 1_000)
        return when {
            load <= 25 -> copy(overlapMs = 1_000, ahead = 1, hold = true)
            load <= 60 -> copy(overlapMs = 1_000, ahead = 2, hold = true)
            load <= 95 -> copy(overlapMs = 500, ahead = 4, hold = true)
            else -> copy(overlapMs = 250, ahead = 1, hold = false)
        }
    }

    fun toMap(): Map<String, Any> = mapOf(
        "model" to (model?.id ?: AUTO),
        "processor" to processor.id,
        "maxLoad" to maxLoad,
        "overlapMs" to overlapMs,
        "ahead" to ahead,
        "hold" to hold,
        "cpuThreads" to cpuThreads,
        "cleanup" to cleanup,
    )

    companion object {
        const val WINDOW_MS = VocalSpectrum.FRAMES * 1000L / VocalSpectrum.MODEL_RATE
        const val DEFAULT_CLEANUP = 30
        private const val AUTO = "auto"

        /** Phones have 3 to 6 fast cores; 4 threads leave the UI and audio their own. */
        private const val AUTO_THREADS = 4

        /** Reads [toMap]'s keys from [values]; missing ones keep [base]'s, the rest are clamped. */
        fun from(values: Map<*, *>, base: VocalTuning = VocalTuning()): VocalTuning {
            fun int(key: String, current: Int, range: IntRange) =
                ((values[key] as? Number)?.toInt() ?: current).coerceIn(range)
            return VocalTuning(
                model = when (val id = values["model"] as? String) {
                    null -> base.model
                    AUTO -> null
                    else -> VocalModelKind.fromId(id) ?: base.model
                },
                processor = VocalProcessor.fromId(values["processor"] as? String) ?: base.processor,
                maxLoad = int("maxLoad", base.maxLoad, 20..95),
                overlapMs = int("overlapMs", base.overlapMs, 250..2_000),
                ahead = int("ahead", base.ahead, 1..6),
                hold = values["hold"] as? Boolean ?: base.hold,
                cpuThreads = int("cpuThreads", base.cpuThreads, 0..16),
                cleanup = int("cleanup", base.cleanup, 0..100),
            )
        }
    }
}

/** How long one window takes a model on its best backend. */
internal data class VocalMeasurement(
    val backend: VocalBackend,
    val wallMs: Long,
    /** Whether every backend was tried; otherwise the search ended at one fast enough. */
    val complete: Boolean = true,
) {
    /** The GPU draws the screen too, so its time counts double: lyrics must stay smooth. */
    val costMs: Long get() = if (backend == VocalBackend.WEBGPU) 2 * wallMs else wallMs
}

/** A backend that failed, or whose output was wrong, in the times [bestBackend] reads. */
internal const val VOCAL_REFUSED = -1L

/**
 * Free memory [backend] needs to open [kind] and run it once, in MB, as
 * measured on a Snapdragon 8 Elite. [compiles]: the NPU has to compile the
 * model first. Android ends an app that asks for more than there is.
 */
internal fun vocalMemoryMb(kind: VocalModelKind, backend: VocalBackend, compiles: Boolean): Int {
    val quality = kind == VocalModelKind.QUALITY
    return when (backend) {
        VocalBackend.WEBGPU -> if (quality) 1_400 else 800
        VocalBackend.QNN -> if (!compiles) (if (quality) 450 else 200) else if (quality) 1_600 else 850
        else -> if (quality) 1_000 else 550
    }
}

/** How the app ended while a backend was being tested. */
internal enum class VocalExit(
    /** What it says against the backend, towards [VOCAL_STRIKES_OUT]. */
    val strikes: Int,
) {
    /** The native code crashed, or Android ran out of memory with the app in use. */
    BACKEND(6),

    /** Out of memory while the app was in the background; other apps had a part in that. */
    MEMORY(3),

    /** Ended for another reason, such as swiped away during the minute the NPU compiles. */
    OTHER(2),

    /** The user or an update closed the app. */
    CLOSED(0),
}

/** This many strikes and a backend is not tried again until the user tests the phone again. */
internal const val VOCAL_STRIKES_OUT = 6

/** An accelerator must be this much faster than the CPU to replace it. */
private const val ACCELERATOR_SPEEDUP = 0.75

/** What to time for [processor] besides the CPU, which every other one is checked against, in order. */
internal fun vocalCandidates(processor: VocalProcessor, available: Collection<VocalBackend>): List<VocalBackend> =
    listOf(VocalBackend.QNN, VocalBackend.WEBGPU, VocalBackend.NNAPI, VocalBackend.XNNPACK)
        .filter { it in available && it in processor.backends }

/**
 * The fastest of [times] that [processor] allows, or null while too little
 * is timed to tell. A processor that cannot run the model leaves the CPU.
 */
internal fun bestBackend(
    processor: VocalProcessor,
    available: Collection<VocalBackend>,
    times: Map<VocalBackend, Long>,
): VocalMeasurement? {
    val candidates = vocalCandidates(processor, available)
    val complete = candidates.all { it in times }
    val usable = candidates.filter { (times[it] ?: VOCAL_REFUSED) >= 0 }
    val cpu = times[VocalBackend.CPU]
    val fastest = usable.minByOrNull { VocalMeasurement(it, times.getValue(it)).costMs }
    if (processor == VocalProcessor.NPU || processor == VocalProcessor.GPU) {
        if (fastest != null) return VocalMeasurement(fastest, times.getValue(fastest), complete)
        return if (complete && cpu != null) VocalMeasurement(VocalBackend.CPU, cpu) else null
    }
    if (cpu == null) {
        // Enough for an accelerator; its speed against the CPU was seen before.
        return usable.firstOrNull { it.accelerator }?.let { VocalMeasurement(it, times.getValue(it), complete = false) }
    }
    if (fastest == null) return VocalMeasurement(VocalBackend.CPU, cpu, complete)
    val wall = times.getValue(fastest)
    val replaces = if (fastest.accelerator) wall < cpu * ACCELERATOR_SPEEDUP else wall < cpu
    return if (replaces) VocalMeasurement(fastest, wall, complete) else VocalMeasurement(VocalBackend.CPU, cpu, complete)
}

/** The next step towards the model that suits the phone. */
internal sealed interface VocalPlan {
    /** [kind] has to be timed on this phone first. */
    data class Measure(val kind: VocalModelKind) : VocalPlan

    data class Use(val kind: VocalModelKind, val backend: VocalBackend) : VocalPlan
}

/**
 * Picks the best sounding of [kinds] that stays within [budgetMs], and the
 * fastest when none does. A model is measured only once every better one is
 * too slow, so a fast phone never downloads the light one.
 */
internal fun planVocalModel(
    budgetMs: Long,
    kinds: List<VocalModelKind> = VocalModelKind.entries,
    measured: (VocalModelKind) -> VocalMeasurement?,
): VocalPlan {
    val tried = mutableListOf<Pair<VocalModelKind, VocalMeasurement>>()
    for (kind in kinds) {
        val result = measured(kind) ?: return VocalPlan.Measure(kind)
        if (result.costMs <= budgetMs) return VocalPlan.Use(kind, result.backend)
        // A faster backend may be left to try for this shorter budget.
        if (!result.complete) return VocalPlan.Measure(kind)
        tried += kind to result
    }
    val (kind, result) = tried.minBy { it.second.costMs }
    return VocalPlan.Use(kind, result.backend)
}
