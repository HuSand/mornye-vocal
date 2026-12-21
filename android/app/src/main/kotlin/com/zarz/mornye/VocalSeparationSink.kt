package com.zarz.mornye

import android.util.Log
import androidx.annotation.OptIn
import androidx.media3.common.C
import androidx.media3.common.MimeTypes
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.DefaultLoadControl
import androidx.media3.exoplayer.LoadControl
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.audio.ForwardingAudioSink
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * media3 loads a song on the phone up to 50 seconds past the position and then
 * not again until one second is left, and stops a high resolution stream at 13
 * MB. The separation has read all of that long before it is played. The decoder
 * then had nothing left, the position stood still and nothing was ever loaded
 * again. So loading goes on while the separation needs it.
 */
@OptIn(UnstableApi::class)
internal class VocalLoadControl(private val readAhead: VocalReadAhead) : DefaultLoadControl() {
    override fun shouldContinueLoading(parameters: LoadControl.Parameters): Boolean =
        super.shouldContinueLoading(parameters) ||
            VocalReadAhead.runsShort(parameters.bufferedDurationUs, readAhead.heldUs)
}

/**
 * Separates vocals from the PCM on its way into [sink] (see [VocalStream]).
 * It sits outside the equalizer, so the equalizer shapes the mix the user
 * hears.
 *
 * Nothing changes until the model is ready and the user moves the mix away
 * from zero; from then on, until a seek or the next format, the audio plays
 * one window (about six seconds of decoded input) behind the decoder. The
 * media timestamps passed on are those of the frames written, so media3's
 * position stays with what is heard.
 *
 * A new format waits until the frames of the old one are written, so a
 * gapless change keeps the end of the previous song.
 *
 * media3 calls [handleBuffer] only while the decoder has output. The windows
 * held here must play on without it, so each reading of the position, which
 * the player does on every round, writes them too.
 */
@OptIn(UnstableApi::class)
internal class VocalSeparationSink(sink: AudioSink, readAhead: VocalReadAhead) : ForwardingAudioSink(sink) {
    private var sampleRate = 0
    private var channels = 0
    private var encoding = C.ENCODING_INVALID
    private var stream: VocalStream? = null
    private var pendingConfig: AudioSink.AudioSinkConfig? = null
    private var skipLogged = false

    /** Media time of the stream's first frame and the frames taken and written since. */
    private var startUs = C.TIME_UNSET
    private var takenFrames = 0L
    private var writtenFrames = 0L

    /** The real sink has only part of a buffer it got directly, and takes no other before the rest. */
    private var passing = false

    /** What writing outside [handleBuffer] ran into; media3 takes it only from there. */
    private var failure: Exception? = null
    @Volatile private var listener: AudioSink.Listener? = null

    private var out: ByteBuffer = ByteBuffer.allocateDirect(0)
    private var outUs = 0L

    private val supported
        get() = (encoding == C.ENCODING_PCM_16BIT || encoding == C.ENCODING_PCM_FLOAT) &&
            channels in 1..2 && sampleRate in 8_000..384_000

    init {
        readAhead.add { if (stream == null) 0L else (takenFrames - writtenFrames) * C.MICROS_PER_SECOND / sampleRate }
    }

    override fun setListener(listener: AudioSink.Listener) {
        this.listener = listener
        super.setListener(listener)
    }

    override fun getCurrentPositionUs(sourceEnded: Boolean): Long {
        val current = stream
        if (current != null && failure == null) {
            try {
                drainStream(current)
            } catch (error: Exception) {
                failure = error
            }
        }
        return super.getCurrentPositionUs(sourceEnded)
    }

    override fun configure(config: AudioSink.AudioSinkConfig) {
        val format = config.format
        if (stream != null && format.sampleMimeType == MimeTypes.AUDIO_RAW && format.pcmEncoding == encoding &&
            format.sampleRate == sampleRate && format.channelCount == channels
        ) {
            // Same PCM (a gapless next song): the stream carries on across it.
            super.configure(config)
            return
        }
        if (stream != null) {
            // Written once the old frames are out (see handleBuffer).
            pendingConfig = config
            stream?.endOfInput()
            return
        }
        applyConfig(config)
    }

    private fun applyConfig(config: AudioSink.AudioSinkConfig) {
        super.configure(config)
        val format = config.format
        val raw = format.sampleMimeType == MimeTypes.AUDIO_RAW
        encoding = if (raw) format.pcmEncoding else C.ENCODING_INVALID
        sampleRate = format.sampleRate
        channels = format.channelCount
        VocalSeparation.formatSupported = raw && supported
        skipLogged = false
        Log.i(TAG, "Sink format: ${format.sampleMimeType} encoding $encoding, $channels ch at $sampleRate Hz")
    }

    override fun handleBuffer(buffer: ByteBuffer, presentationTimeUs: Long, encodedAccessUnitCount: Int): Boolean {
        failure?.let {
            failure = null
            throw it
        }
        var current = stream
        if (current == null) {
            if (passing || !startStream(buffer, presentationTimeUs)) {
                val taken = super.handleBuffer(buffer, presentationTimeUs, encodedAccessUnitCount)
                passing = !taken
                return taken
            }
            current = requireNotNull(stream)
        }
        if (pendingConfig != null) {
            // The previous format's frames go out first; this buffer belongs to the next.
            drainStream(current)
            if (!current.drained || out.hasRemaining()) return false
            finishStream()
            applyConfig(requireNotNull(pendingConfig))
            pendingConfig = null
            return handleBuffer(buffer, presentationTimeUs, encodedAccessUnitCount)
        }
        // Input is taken whenever the stream has room, even while the real
        // sink is full: the model must run windows ahead of playback. Gating
        // it on the output let decoders with small buffers (AAC, MP3) feed
        // slower than real time, so later windows played before separation.
        drainStream(current)
        takenFrames += current.write(buffer)
        drainStream(current)
        return !buffer.hasRemaining()
    }

    private fun startStream(buffer: ByteBuffer, presentationTimeUs: Long): Boolean {
        val model = VocalSeparation.model
        if (model == null || VocalSeparation.mix == 0 || !supported || !buffer.hasRemaining()) {
            if (!skipLogged && VocalSeparation.mix != 0) {
                skipLogged = true
                Log.i(TAG, "Not separating: model ${model != null}, supported $supported, encoding $encoding")
            }
            return false
        }
        stream = VocalStream(
            sampleRate = sampleRate,
            channels = channels,
            floatPcm = encoding == C.ENCODING_PCM_FLOAT,
            // The model may be replaced between windows, always on this worker.
            separator = VocalSeparation::separate,
            worker = VocalSeparation.worker,
            mix = VocalSeparation::mixLevel,
            overlapMs = VocalSeparation.tuning.overlapMs,
            ahead = { VocalSeparation.tuning.ahead },
            hold = { VocalSeparation.tuning.hold },
            skipInference = VocalSeparation::idle,
            revision = VocalSeparation::revision,
            // The player sleeps up to a second between rounds; this wakes it.
            onWindowDone = { listener?.onOffloadBufferEmptying() },
        ).apply {
            onFailure = { Log.w(TAG, "Vocal separation failed for this stream", it) }
            onStarted = { separated ->
                VocalSeparation.active = separated
                Log.i(
                    TAG,
                    if (separated) "Separated audio playing (${VocalSeparation.describe()})"
                    else "First vocals were late; playing the original",
                )
            }
            onLate = { count ->
                Log.w(TAG, "Vocals late for a window ($count so far, ${VocalSeparation.describe()})")
                VocalSeparation.reportLate()
            }
        }
        startUs = presentationTimeUs
        takenFrames = 0
        writtenFrames = 0
        VocalSeparation.active = false
        Log.i(TAG, "Separating vocals: $channels ch at $sampleRate Hz, encoding $encoding, ${VocalSeparation.describe()}")
        return true
    }

    /** Writes what the stream has ready; stops when the real sink is full. */
    private fun drainStream(current: VocalStream) {
        while (true) {
            if (!flushOut()) return
            val frameBytes = channels * if (encoding == C.ENCODING_PCM_FLOAT) 4 else 2
            if (out.capacity() < CHUNK_FRAMES * frameBytes) {
                out = ByteBuffer.allocateDirect(CHUNK_FRAMES * frameBytes).order(ByteOrder.nativeOrder())
            }
            out.clear()
            val frames = current.read(out, CHUNK_FRAMES)
            out.flip()
            if (frames == 0) return
            outUs = startUs + writtenFrames * C.MICROS_PER_SECOND / sampleRate
            writtenFrames += frames
        }
    }

    /** Hands the pending chunk to the real sink; true once it took all of it. */
    private fun flushOut(): Boolean {
        if (!out.hasRemaining()) return true
        super.handleBuffer(out, outUs, 1)
        return !out.hasRemaining()
    }

    private fun finishStream() {
        stream?.cancel()
        stream = null
        out.clear()
        out.limit(0)
        startUs = C.TIME_UNSET
        takenFrames = 0
        writtenFrames = 0
        VocalSeparation.active = false
    }

    override fun playToEndOfStream() {
        val current = stream
        if (current != null) {
            current.endOfInput()
            drainStream(current)
            if (!current.drained || out.hasRemaining()) return
        }
        super.playToEndOfStream()
    }

    override fun isEnded(): Boolean {
        val current = stream
        if (current != null && (!current.drained || out.hasRemaining())) return false
        return super.isEnded()
    }

    override fun hasPendingData(): Boolean {
        val current = stream
        return super.hasPendingData() || out.hasRemaining() || (current != null && current.hasPendingOutput)
    }

    override fun flush() {
        finishStream()
        passing = false
        failure = null
        pendingConfig?.let { config ->
            pendingConfig = null
            applyConfig(config)
        }
        super.flush()
    }

    override fun reset() {
        finishStream()
        passing = false
        failure = null
        pendingConfig = null
        super.reset()
    }

    private companion object {
        const val TAG = "VocalSeparation"
        const val CHUNK_FRAMES = 4096
    }
}
