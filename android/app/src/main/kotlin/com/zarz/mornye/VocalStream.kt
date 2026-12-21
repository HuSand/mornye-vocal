package com.zarz.mornye

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.ArrayDeque
import java.util.concurrent.Executor
import kotlin.math.abs
import kotlin.math.roundToInt

/** Runs the vocal model on one window of 44.1 kHz stereo PCM. */
internal fun interface VocalSeparator {
    /** Writes the estimated vocals of [stereo] into [vocals]; both [VocalSpectrum.FRAMES] stereo frames. */
    fun separate(stereo: FloatArray, vocals: FloatArray)
}

/**
 * Delays a mono or stereo PCM stream by one model window (about six seconds of
 * input) so the worker can estimate its vocals, then mixes them back in.
 *
 * The song is cut into windows of [VocalSpectrum.FRAMES] model frames that
 * overlap by [overlap]. Window `i` plays its frames from 0 until [step]; the
 * overlap fades from the previous window's tail into this window, which
 * hides the edges where the model sees reflected audio.
 *
 * Playback starts once [ahead] windows are separated. A window whose vocals
 * are late then holds playback, while [hold] says so, until [ahead] windows
 * are ready again; a model that fails, stalls for [STALL_NS] or takes longer
 * than [MAX_HOLD_NS] lets the original play. Without [hold] the original
 * plays until the vocals arrive, and windows already played are skipped so
 * the model catches up.
 *
 * [mix] is in -1..1: below zero removes vocals (karaoke), above zero removes
 * the accompaniment. A new [revision] separates the windows that have not
 * played yet again, so a changed setting is heard from the next one.
 *
 * All methods except the worker job run on one thread (media3's playback
 * thread). No Android types, so JVM tests run it.
 */
internal class VocalStream(
    val sampleRate: Int,
    val channels: Int,
    val floatPcm: Boolean,
    private val separator: VocalSeparator,
    private val worker: Executor,
    private val mix: () -> Float,
    overlapMs: Int = 1_000,
    private val ahead: () -> Int = { 1 },
    private val hold: () -> Boolean = { true },
    private val skipInference: () -> Boolean = { false },
    private val revision: () -> Int = { 0 },
    /** Called on the worker whenever a window is done, so a waiting player looks again at once. */
    private val onWindowDone: () -> Unit = {},
    private val nanoTime: () -> Long = System::nanoTime,
) {
    init {
        require(channels == 1 || channels == 2) { "Mono or stereo only" }
    }

    private val modelRate = VocalSpectrum.MODEL_RATE
    val windowFrames = ((VocalSpectrum.FRAMES.toLong() * sampleRate + modelRate - 1) / modelRate).toInt()
    val overlap = (sampleRate.toLong() * overlapMs / 1000).toInt()
    val step = windowFrames - overlap
    private val bytesPerSample = if (floatPcm) 4 else 2
    private val frameBytes = bytesPerSample * channels

    /** Enough to keep [ahead] windows ready while one plays; fewer at high rates, whose windows are large. */
    private val maxWindows get() = minOf(
        maxOf(3, ahead() + 2),
        if (sampleRate > 96_000) 2 else if (sampleRate > 48_000) 4 else 8,
    )
    private val rampStep = 1f / (sampleRate * RAMP_SECONDS)

    private class Window(val original: FloatArray, val validFrames: Int, val submittedAt: Long) {
        @Volatile var vocals: FloatArray? = null
        @Volatile var finished = false

        /** Being heard, so its vocals stay as they are. */
        @Volatile var playing = false

        /** Played out, so its vocals are no longer needed. */
        @Volatile var gone = false

        /** Frames this window plays: [step] when a later window follows, else [validFrames]. */
        var end = -1
    }

    private var filling = FloatArray(windowFrames * channels)
    private var filled = 0
    private val windows = ArrayDeque<Window>()
    private var previous: Window? = null
    private var played = 0
    private var started = false
    private var inputEnded = false
    private var currentMix = 0f
    private var lateWindows = 0
    private var seenRevision = revision()

    /** Waiting for [ahead] windows, at the start or after falling behind, since [waitingSince]. */
    private var waiting = true
    private var waitingSince = NOT_SET
    @Volatile private var lastResultAt = NOT_SET

    @Volatile private var failed = false
    @Volatile private var cancelled = false

    // Worker-only scratch.
    private val toModel = if (sampleRate == modelRate) null else VocalResampler(sampleRate, modelRate)
    private val fromModel = if (sampleRate == modelRate) null else VocalResampler(modelRate, sampleRate)
    private val stereoSource by lazy { FloatArray(windowFrames * 2) }
    private val stereoVocals by lazy { FloatArray(windowFrames * 2) }
    private val modelIn by lazy { FloatArray(VocalSpectrum.FRAMES * 2) }
    private val modelOut by lazy { FloatArray(VocalSpectrum.FRAMES * 2) }

    /** Whether the last window failed in the model; the stream then plays the original. */
    val inferenceFailed get() = failed

    /** Consumes PCM from [input] while there is room; returns the frames taken. */
    fun write(input: ByteBuffer): Int {
        if (inputEnded) return 0
        var taken = 0
        val order = input.order()
        input.order(ByteOrder.LITTLE_ENDIAN)
        try {
            while (input.remaining() >= frameBytes) {
                if (filled == windowFrames && !submitFull()) break
                val frames = minOf(windowFrames - filled, input.remaining() / frameBytes)
                val first = filled * channels
                val last = first + frames * channels
                if (floatPcm) {
                    for (i in first until last) {
                        val value = input.float
                        filling[i] = if (value.isFinite()) value else 0f
                    }
                } else {
                    for (i in first until last) filling[i] = input.short / 32768f
                }
                filled += frames
                taken += frames
            }
            if (filled == windowFrames) submitFull()
        } finally {
            input.order(order)
        }
        return taken
    }

    /** No more input: the last partial window is separated and played out. */
    fun endOfInput() {
        if (inputEnded) return
        inputEnded = true
        val last = windows.peekLast()
        val carried = if (last == null) 0 else overlap
        if (filled > carried) {
            last?.end = step
            submit(filling, filled).end = filled
        } else {
            last?.end = last.validFrames
        }
        filled = 0
    }

    /**
     * Mixes up to [maxFrames] output frames into [output] (native order PCM in
     * the input's encoding); returns the frames written.
     */
    fun read(output: ByteBuffer, maxFrames: Int): Int {
        separateAgain()
        var written = 0
        while (written < maxFrames) {
            val window = windows.peekFirst() ?: break
            if (played == 0 && mustWait(window)) break
            window.playing = true
            val vocals = window.vocals
            val limit = if (window.end >= 0) window.end else step
            if (played >= limit) {
                if (window.end < 0) break
                advance()
                continue
            }
            val frames = minOf(maxFrames - written, limit - played)
            render(window, vocals, output, frames)
            written += frames
            if (!started) {
                started = true
                onStarted(vocals != null)
            }
        }
        return written
    }

    /** Follows [revision]; the windows keep their vocals until the new ones are ready. */
    private fun separateAgain() {
        val wanted = revision()
        if (wanted == seenRevision) return
        seenRevision = wanted
        for (window in windows) {
            if (window.finished && !window.playing) worker.execute { separate(window) }
        }
    }

    /** Whether [first], about to play, has to wait for vocals. */
    private fun mustWait(first: Window): Boolean {
        val ready = windows.indexOfFirst { it.vocals == null && !it.finished }.let { if (it < 0) windows.size else it }
        val late = started && !waiting && ready == 0 && !failed && !skipInference()
        if (late) {
            lateWindows++
            onLate(lateWindows)
            waiting = hold()
        }
        if (!waiting) return false
        val now = nanoTime()
        if (waitingSince == NOT_SET) waitingSince = now
        val wanted = if (started && !hold()) 0 else minOf(ahead(), maxWindows)
        val progressAt = if (lastResultAt == NOT_SET) first.submittedAt else maxOf(first.submittedAt, lastResultAt)
        if (ready < wanted && !(inputEnded && ready == windows.size) && !failed && !skipInference() &&
            now - progressAt < STALL_NS && now - waitingSince < MAX_HOLD_NS
        ) return true
        waiting = false
        waitingSince = NOT_SET
        return false
    }

    /** Whether frames are still buffered or being separated. */
    val hasPendingOutput get() = windows.isNotEmpty() || filled > 0

    /** Every buffered frame has been read after [endOfInput]. */
    val drained get() = inputEnded && windows.isEmpty()

    fun cancel() {
        cancelled = true
        windows.forEach { it.gone = true }
        windows.clear()
        previous = null
    }

    private fun advance() {
        previous = windows.pollFirst()?.also { it.gone = true }
        played = 0
    }

    private fun submitFull(): Boolean {
        if (windows.size >= maxWindows) return false
        windows.peekLast()?.end = step
        val full = filling
        filling = FloatArray(windowFrames * channels)
        full.copyInto(filling, 0, step * channels, windowFrames * channels)
        filled = overlap
        submit(full, windowFrames)
        return true
    }

    private fun submit(pcm: FloatArray, frames: Int): Window {
        if (frames < windowFrames) pcm.fill(0f, frames * channels)
        val window = Window(pcm, frames, nanoTime())
        windows.addLast(window)
        worker.execute { separate(window) }
        return window
    }

    private fun separate(window: Window) {
        try {
            if (cancelled || failed || window.gone || skipInference()) return
            val stereo = if (channels == 2) window.original else stereoSource.also {
                for (frame in 0 until windowFrames) {
                    val value = window.original[frame]
                    it[2 * frame] = value
                    it[2 * frame + 1] = value
                }
            }
            val result = FloatArray(windowFrames * channels)
            val vocals = if (channels == 2) result else stereoVocals
            if (toModel == null) {
                separator.separate(stereo, vocals)
            } else {
                toModel.resample(stereo, modelIn)
                separator.separate(modelIn, modelOut)
                requireNotNull(fromModel).resample(modelOut, vocals)
            }
            if (channels == 1) {
                for (frame in 0 until windowFrames) result[frame] = 0.5f * (vocals[2 * frame] + vocals[2 * frame + 1])
            }
            if (!cancelled && !(window.playing && window.vocals != null)) window.vocals = result
        } catch (error: Throwable) {
            failed = true
            onFailure(error)
        } finally {
            window.finished = true
            lastResultAt = nanoTime()
            if (!cancelled) onWindowDone()
        }
    }

    /** Reports a model failure; the stream keeps playing the original. */
    var onFailure: (Throwable) -> Unit = {}

    /** Called once, as the first frames go out: true when they are separated. */
    var onStarted: (separated: Boolean) -> Unit = {}

    /** Called when a later window's vocals are not ready as it starts, with the count so far. */
    var onLate: (count: Int) -> Unit = {}

    private fun render(window: Window, vocals: FloatArray?, output: ByteBuffer, frames: Int) {
        val target = if (vocals == null) 0f else mix().coerceIn(-1f, 1f)
        val prev = previous
        val prevVocals = prev?.vocals
        for (n in 0 until frames) {
            val frame = played + n
            if (currentMix != target) {
                currentMix = if (abs(target - currentMix) <= rampStep) target
                else currentMix + if (target > currentMix) rampStep else -rampStep
            }
            val fade = if (prev == null || frame >= overlap) 1f else frame / overlap.toFloat()
            val base = frame * channels
            for (channel in 0 until channels) {
                val index = base + channel
                var value = mixSample(window.original[index], vocals, index, currentMix)
                if (fade < 1f && prev != null) {
                    val prevIndex = (step + frame) * channels + channel
                    val tail = mixSample(prev.original[prevIndex], prevVocals, prevIndex, currentMix)
                    value = tail + (value - tail) * fade
                }
                if (floatPcm) {
                    output.putFloat(value)
                } else {
                    output.putShort((value * 32768f).roundToInt().coerceIn(-32768, 32767).toShort())
                }
            }
        }
        played += frames
        if (prev != null && played >= overlap) previous = null
    }

    companion object {
        /** Without a window from the model for this long, playback stops waiting. */
        const val STALL_NS = 20_000_000_000L

        /** The longest one wait lasts; the player counts as stuck after [PLAYER_STUCK_MS]. */
        const val MAX_HOLD_NS = 45_000_000_000L
        const val PLAYER_STUCK_MS = 60_000

        private const val NOT_SET = Long.MIN_VALUE
        private const val RAMP_SECONDS = 0.05f

        fun mixSample(input: Float, vocals: FloatArray?, index: Int, level: Float): Float {
            if (vocals == null || level == 0f) return input
            val voice = vocals[index]
            return if (level < 0f) input + level * voice else input + level * (voice - input)
        }
    }
}
