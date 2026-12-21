package com.zarz.mornye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executor
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class VocalSeparationDspTest {
    private fun tone(frames: Int, rate: Int, left: Double, right: Double, amplitude: Double = 0.4) =
        FloatArray(frames * 2).also {
            for (frame in 0 until frames) {
                val t = frame / rate.toDouble()
                it[2 * frame] = (amplitude * sin(2 * PI * left * t)).toFloat()
                it[2 * frame + 1] = (amplitude * sin(2 * PI * right * t + 0.3)).toFloat()
            }
        }

    @Test
    fun forwardMatchesADirectFourierTransform() {
        // The model's 5 x 1024 point FFT, and the 3 x 2048 one of the earlier model.
        checkForward(VocalSpectrum(), intArrayOf(3, 61, 174, 1000, 2047, 2559))
        checkForward(VocalSpectrum(6144, 3072), intArrayOf(3, 61, 174, 1000, 2047, 3071))
    }

    private fun checkForward(spectrum: VocalSpectrum, bins: IntArray) {
        val stereo = tone(VocalSpectrum.FRAMES, VocalSpectrum.MODEL_RATE, 440.0, 1250.0)
        val tensor = FloatArray(spectrum.tensorSize)
        spectrum.forward(stereo, tensor)

        val n = spectrum.fftSize
        val frame = 100
        val start = frame * VocalSpectrum.HOP - n / 2
        for (bin in bins) {
            var lr = 0.0
            var li = 0.0
            var rr = 0.0
            var ri = 0.0
            for (k in 0 until n) {
                val w = 0.5 - 0.5 * cos(2 * PI * k / n)
                val angle = -2 * PI * bin * k / n
                val l = stereo[2 * (start + k)] * w
                val r = stereo[2 * (start + k) + 1] * w
                lr += l * cos(angle)
                li += l * sin(angle)
                rr += r * cos(angle)
                ri += r * sin(angle)
            }
            val index = bin * VocalSpectrum.TIME_STEPS + frame
            val plane = spectrum.plane
            val tolerance = 2e-3 * maxOf(1.0, sqrt(lr * lr + li * li + rr * rr + ri * ri))
            assertEquals(lr, tensor[index].toDouble(), tolerance)
            assertEquals(li, tensor[plane + index].toDouble(), tolerance)
            assertEquals(rr, tensor[2 * plane + index].toDouble(), tolerance)
            assertEquals(ri, tensor[3 * plane + index].toDouble(), tolerance)
        }
    }

    @Test
    fun inverseRestoresTheWholeWindow() {
        // The bins the model does not see come back from the input, so an
        // instrumental equal to the input returns every sample, edges included.
        for (spectrum in listOf(VocalSpectrum(), VocalSpectrum(6144, 2048))) {
            val stereo = tone(VocalSpectrum.FRAMES, VocalSpectrum.MODEL_RATE, 523.0, 2100.0)
            val tensor = FloatArray(spectrum.tensorSize)
            val restored = FloatArray(stereo.size)
            spectrum.forward(stereo, tensor)
            spectrum.inverse(tensor, restored)
            var worst = 0f
            for (i in stereo.indices) worst = maxOf(worst, abs(stereo[i] - restored[i]))
            assertTrue("worst error $worst at ${spectrum.fftSize}", worst < 1e-3f)
        }
    }

    @Test
    fun inverseScalesOnlyTheModelBins() {
        val spectrum = VocalSpectrum()
        val stereo = tone(VocalSpectrum.FRAMES, VocalSpectrum.MODEL_RATE, 523.0, 2100.0)
        val tensor = FloatArray(spectrum.tensorSize)
        val restored = FloatArray(stereo.size)
        spectrum.forward(stereo, tensor)
        spectrum.inverse(tensor, restored, gain = 1.5f)
        val edge = 2 * VocalSpectrum.FFT_SIZE
        var worst = 0f
        for (i in edge until stereo.size - edge) worst = maxOf(worst, abs(1.5f * stereo[i] - restored[i]))
        assertTrue("worst error $worst", worst < 2e-3f)
    }

    @Test
    fun resamplerKeepsATonesLevelAndPitch() {
        val source = tone(48_000, 48_000, 1000.0, 3000.0, amplitude = 0.5)
        val target = FloatArray(44_100 * 2)
        VocalResampler(48_000, 44_100).resample(source, target)
        val expected = tone(44_100, 44_100, 1000.0, 3000.0, amplitude = 0.5)
        var worst = 0f
        // Skip the held edges.
        for (i in 200 until target.size - 200) worst = maxOf(worst, abs(expected[i] - target[i]))
        assertTrue("worst error $worst", worst < 5e-3f)
    }

    private fun pcm16(samples: FloatArray): ByteBuffer =
        ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN).also { buffer ->
            for (value in samples) buffer.putShort((value * 32767).toInt().toShort())
            buffer.flip()
        }

    private fun runStream(rate: Int, seconds: Int, mix: Float, separator: VocalSeparator): Pair<ShortArray, ShortArray> {
        val input = tone(rate * seconds, rate, 330.0, 660.0)
        val bytes = pcm16(input)
        val original = ShortArray(input.size).also { bytes.duplicate().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(it) }
        val direct = Executor { it.run() }
        val stream = VocalStream(rate, 2, false, separator, direct, { mix })
        val output = ByteBuffer.allocate(original.size * 2 + 4096).order(ByteOrder.LITTLE_ENDIAN)
        val chunk = ByteBuffer.allocate(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
        var guard = 0
        while (bytes.hasRemaining() && guard++ < 100_000) {
            val slice = bytes.slice().order(ByteOrder.LITTLE_ENDIAN)
            slice.limit(minOf(slice.limit(), 3000 * 4))
            stream.write(slice)
            bytes.position(bytes.position() + slice.position())
            chunk.clear()
            stream.read(chunk, 4096)
            chunk.flip()
            output.put(chunk)
        }
        stream.endOfInput()
        while (!stream.drained && guard++ < 100_000) {
            chunk.clear()
            stream.read(chunk, 4096)
            chunk.flip()
            output.put(chunk)
        }
        output.flip()
        val produced = ShortArray(output.remaining() / 2).also { output.asShortBuffer().get(it) }
        return original to produced
    }

    @Test
    fun zeroMixPlaysEveryFrameUnchanged() {
        val (original, produced) = runStream(44_100, 14, 0f) { stereo, vocals -> stereo.copyInto(vocals) }
        assertEquals(original.size, produced.size)
        for (i in original.indices) assertTrue("sample $i", abs(original[i] - produced[i]) <= 1)
    }

    @Test
    fun karaokeSubtractsTheEstimatedVocals() {
        // A model that hears half of everything as vocals.
        val half = VocalSeparator { stereo, vocals -> for (i in stereo.indices) vocals[i] = 0.5f * stereo[i] }
        val (original, produced) = runStream(48_000, 15, -1f, half)
        assertEquals(original.size, produced.size)
        // Past the fade-in at the start, the output is half the input.
        for (i in 48_000 * 2 until original.size - 400) {
            assertTrue("sample $i", abs(original[i] / 2 - produced[i]) <= 40)
        }
    }

    @Test
    fun mixSampleCoversBothDirections() {
        val vocals = floatArrayOf(0.25f)
        assertEquals(0.75f, VocalStream.mixSample(1f, vocals, 0, -1f), 1e-6f)
        assertEquals(0.25f, VocalStream.mixSample(1f, vocals, 0, 1f), 1e-6f)
        assertEquals(1f, VocalStream.mixSample(1f, vocals, 0, 0f), 1e-6f)
        assertEquals(1f, VocalStream.mixSample(1f, null, 0, -1f), 1e-6f)
    }

    @Test
    fun lateVocalsHoldPlaybackInsteadOfPlayingTheOriginal() {
        val rate = 44_100
        val queued = ArrayDeque<Runnable>()
        val silence = VocalSeparator { stereo, vocals -> stereo.copyInto(vocals) }
        var clock = 0L
        val stream = VocalStream(rate, 2, false, silence, Executor { queued.addLast(it) }, { -1f }, nanoTime = { clock })
        var holds = 0
        stream.onLate = { holds = it }
        val input = pcm16(tone(rate * 20, rate, 330.0, 660.0))
        while (input.hasRemaining() && stream.write(input) > 0) Unit
        val chunk = ByteBuffer.allocate(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
        fun read(): Int { chunk.clear(); return stream.read(chunk, 4096) }

        queued.removeFirst().run()
        var played = 0
        while (true) { val frames = read(); if (frames == 0) break; played += frames }
        // The first window plays to its step, then waits for the second.
        assertEquals(stream.step, played)
        assertEquals(1, holds)
        assertEquals(0, read())
        queued.removeFirst().run()
        assertTrue(read() > 0)
        // A model that never answers lets the original play after the wait.
        while (read() > 0) Unit
        clock += VocalStream.STALL_NS + 1
        assertTrue(read() > 0)
    }

    @Test
    fun aVocalModelLeavesUnseenBinsSilent() {
        // Above the light model's 2048 bins (14.7 kHz) nothing may pass as vocals.
        val spectrum = VocalSpectrum(VocalModelKind.LIGHT.fftSize, VocalModelKind.LIGHT.bins)
        val stereo = tone(VocalSpectrum.FRAMES, VocalSpectrum.MODEL_RATE, 18_000.0, 18_000.0)
        val tensor = FloatArray(spectrum.tensorSize)
        val vocals = FloatArray(stereo.size)
        spectrum.forward(stereo, tensor)
        spectrum.inverse(tensor, vocals, keepOutside = false)
        val edge = 2 * spectrum.fftSize
        var worst = 0f
        for (i in edge until stereo.size - edge) worst = maxOf(worst, abs(vocals[i]))
        assertTrue("worst leak $worst", worst < 1e-3f)
    }

    /** A 44.1 kHz stream whose model runs only when [Late.run] says so. */
    private inner class Late(
        seconds: Int,
        overlapMs: Int = 1_000,
        ahead: Int = 1,
        hold: Boolean = true,
        idle: () -> Boolean = { false },
    ) {
        val jobs = ArrayDeque<Runnable>()
        var clock = 0L
        var late = 0
        var inferences = 0
        private val chunk = ByteBuffer.allocate(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
        private val input = pcm16(tone(44_100 * seconds, 44_100, 330.0, 660.0))
        val stream = VocalStream(
            44_100, 2, false,
            { stereo, vocals -> inferences++; stereo.copyInto(vocals) },
            Executor { jobs.addLast(it) },
            { -1f },
            overlapMs = overlapMs,
            ahead = { ahead },
            hold = { hold },
            skipInference = idle,
            nanoTime = { clock },
        ).also { it.onLate = { count -> late = count } }

        init { feed() }

        fun feed() { while (input.hasRemaining() && stream.write(input) > 0) Unit }
        fun run() = jobs.removeFirst().run()

        /** Plays until the stream waits or ends; the loudest sample of it tells karaoke from the original. */
        fun play(): Pair<Int, Int> {
            var frames = 0
            var peak = 0
            while (true) {
                chunk.clear()
                val count = stream.read(chunk, 4096)
                if (count == 0) return frames to peak
                chunk.flip()
                while (chunk.hasRemaining()) peak = maxOf(peak, abs(chunk.short.toInt()))
                frames += count
            }
        }
    }

    @Test
    fun playbackStartsOnceTheWantedWindowsAreReady() {
        val song = Late(seconds = 40, ahead = 3)
        song.run()
        song.run()
        assertEquals(0, song.play().first)
        song.run()
        assertEquals(3 * song.stream.step, song.play().first)
        // Fallen behind: it waits for three windows again, not one.
        assertEquals(1, song.late)
        song.feed()
        song.run()
        assertEquals(0, song.play().first)
    }

    @Test
    fun theLastWindowsDoNotWaitForMore() {
        val song = Late(seconds = 8, ahead = 6)
        song.stream.endOfInput()
        while (song.jobs.isNotEmpty()) song.run()
        assertEquals(44_100 * 8, song.play().first)
        assertTrue(song.stream.drained)
    }

    @Test
    fun withoutHoldingLateVocalsLeaveTheOriginal() {
        val song = Late(seconds = 20, hold = false)
        assertEquals(0, song.play().first)
        song.run()
        // The first window plays separated, the late ones unchanged.
        val (frames, peak) = song.play()
        assertTrue("played $frames", frames > 2 * song.stream.step)
        assertTrue("peak $peak", peak > 10_000)
        assertTrue(song.late >= 1)
        // Windows already played are not separated any more.
        val before = song.inferences
        song.run()
        assertEquals(before, song.inferences)
    }

    @Test
    fun aModelThatKeepsWorkingSlowlyIsWaitedForUpToTheLimit() {
        val song = Late(seconds = 40, ahead = 4)
        assertEquals(0, song.play().first)
        repeat(2) { song.clock += 15_000_000_000L; song.run(); assertEquals(0, song.play().first) }
        song.clock += 14_000_000_000L
        assertEquals(0, song.play().first)
        song.clock += 2_000_000_000L
        assertTrue(song.play().first > 0)
        assertTrue(VocalStream.MAX_HOLD_NS / 1_000_000 < VocalStream.PLAYER_STUCK_MS)
    }

    @Test
    fun anIdleMixNeverCountsAsLate() {
        val song = Late(seconds = 20, idle = { true })
        assertTrue(song.play().first > 0)
        assertEquals(0, song.late)
    }

    @Test
    fun everyOverlapKeepsTheSongWhole() {
        for (overlapMs in listOf(250, 700, 2_000)) {
            val song = Late(seconds = 21, overlapMs = overlapMs)
            var played = 0
            repeat(20) {
                song.feed()
                while (song.jobs.isNotEmpty()) song.run()
                played += song.play().first
                if (it == 10) song.stream.endOfInput()
            }
            assertEquals("overlap $overlapMs", 44_100 * 21, played)
        }
    }

    @Test
    fun theBestModelWithinTheBudgetIsChosen() {
        val npu = VocalMeasurement(VocalBackend.QNN, 190)
        val slow = VocalMeasurement(VocalBackend.CPU, 8_000)
        val light = VocalMeasurement(VocalBackend.CPU, 2_900)
        val budget = VocalTuning().budgetMs
        fun plan(budgetMs: Long, quality: VocalMeasurement?, other: VocalMeasurement? = null) =
            planVocalModel(budgetMs) { if (it == VocalModelKind.QUALITY) quality else other }

        assertEquals(VocalPlan.Measure(VocalModelKind.QUALITY), plan(budget, null))
        // A fast phone never asks for the light model.
        assertEquals(VocalPlan.Use(VocalModelKind.QUALITY, VocalBackend.QNN), plan(budget, npu))
        assertEquals(VocalPlan.Measure(VocalModelKind.LIGHT), plan(budget, slow))
        assertEquals(VocalPlan.Use(VocalModelKind.LIGHT, VocalBackend.CPU), plan(budget, slow, light))
        // Nothing fits: the fastest is used.
        assertEquals(VocalPlan.Use(VocalModelKind.LIGHT, VocalBackend.CPU), plan(1_000, slow, light))
        // A search that ended early goes on when the budget shrinks.
        assertEquals(VocalPlan.Measure(VocalModelKind.QUALITY), plan(1_000, slow.copy(wallMs = 1_500, complete = false)))
    }

    @Test
    fun aChosenModelIsUsedHoweverSlow() {
        val slow = VocalMeasurement(VocalBackend.CPU, 8_000)
        assertEquals(
            VocalPlan.Use(VocalModelKind.QUALITY, VocalBackend.CPU),
            planVocalModel(1_000, listOf(VocalModelKind.QUALITY)) { slow },
        )
    }

    @Test
    fun theProcessorDecidesTheBackend() {
        val phone = setOf(VocalBackend.CPU, VocalBackend.XNNPACK, VocalBackend.WEBGPU, VocalBackend.QNN)
        val times = mapOf(VocalBackend.CPU to 8_300L, VocalBackend.QNN to 200L, VocalBackend.WEBGPU to 1_900L)
        fun best(processor: VocalProcessor, known: Map<VocalBackend, Long> = times, has: Set<VocalBackend> = phone) =
            bestBackend(processor, has, known)

        assertEquals(VocalBackend.QNN, best(VocalProcessor.AUTO)?.backend)
        assertEquals(VocalBackend.QNN, best(VocalProcessor.NPU)?.backend)
        assertEquals(VocalBackend.WEBGPU, best(VocalProcessor.GPU)?.backend)
        assertEquals(VocalBackend.CPU, best(VocalProcessor.CPU)?.backend)
        // Nothing is known about the GPU yet, so it has to be timed.
        assertEquals(null, best(VocalProcessor.GPU, times - VocalBackend.WEBGPU))
        // One that gave wrong output leaves the CPU, and is not tried over and over.
        val refused = best(VocalProcessor.NPU, times + (VocalBackend.QNN to VOCAL_REFUSED))
        assertEquals(VocalMeasurement(VocalBackend.CPU, 8_300), refused)
        // So does one the phone does not have.
        assertEquals(VocalBackend.CPU, best(VocalProcessor.NPU, has = phone - VocalBackend.QNN)?.backend)
    }

    @Test
    fun whatEndedTheAppCountsAgainstTheBackend() {
        fun tries(exit: VocalExit) = (1..100).firstOrNull { it * exit.strikes >= VOCAL_STRIKES_OUT }
        assertEquals(1, tries(VocalExit.BACKEND))
        assertEquals(2, tries(VocalExit.MEMORY))
        assertEquals(3, tries(VocalExit.OTHER))
        assertEquals("closing the app is not the backend's fault", null, tries(VocalExit.CLOSED))
        for (backend in VocalBackend.entries) {
            val light = vocalMemoryMb(VocalModelKind.LIGHT, backend, compiles = true)
            assertTrue(light < vocalMemoryMb(VocalModelKind.QUALITY, backend, compiles = true))
        }
    }

    @Test
    fun everyChoiceSettlesAfterItIsTimed() {
        // Whatever the phone has and however it fails, timing a plan's model leads to an open one.
        val accelerators = listOf(VocalBackend.XNNPACK, VocalBackend.WEBGPU, VocalBackend.QNN, VocalBackend.NNAPI)
        for (mask in 0 until 16) {
            val phone = setOf(VocalBackend.CPU) + accelerators.filterIndexed { i, _ -> mask shr i and 1 == 1 }
            for (wall in listOf(VOCAL_REFUSED, 100L, 3_000L, 20_000L)) {
                val times = (phone - VocalBackend.CPU).associateWith { wall } + (VocalBackend.CPU to 9_000L)
                for (processor in VocalProcessor.entries) {
                    val plan = planVocalModel(2_900) { bestBackend(processor, phone, times) }
                    assertTrue("$phone $wall $processor: $plan", plan is VocalPlan.Use)
                }
            }
        }
    }

    @Test
    fun theTestFitsTheTimingToThePhone() {
        val npu = VocalTuning(cleanup = 50).fitted(200)
        assertEquals(VocalTuning(cleanup = 50), npu)
        val gpu = VocalTuning().fitted(1_900)
        assertTrue(gpu.ahead > npu.ahead && gpu.hold)
        val close = VocalTuning().fitted(4_000)
        assertTrue(close.ahead > gpu.ahead && close.overlapMs < gpu.overlapMs)
        // One that cannot keep up plays on.
        assertTrue(!VocalTuning().fitted(9_000).hold)
    }

    @Test
    fun cleanupTakesOutWhatIsLeftOfTheOtherPart() {
        // Two bins of a song at 1: the first is mostly vocals, the second mostly accompaniment.
        val mixture = FloatArray(8) { if (it < 2) 1f else 0f }
        val heard = floatArrayOf(0.9f, 0.1f, 0f, 0f, 0f, 0f, 0f, 0f)
        fun clean(keepVocals: Boolean, amount: Float) =
            heard.copyOf().also { cleanResidue(mixture, it, keepVocals, amount) }

        for (keepVocals in listOf(false, true)) assertEquals(heard.toList(), clean(keepVocals, 0f).toList())
        val sung = clean(keepVocals = true, 1f)
        assertEquals(0.9f, sung[0], 0.02f)
        assertTrue("${sung[1]}", sung[1] in 0f..0.005f)
        // Karaoke takes these out of the song: all of the first bin, little more of the second.
        val removed = clean(keepVocals = false, 1f)
        assertTrue("${removed[0]}", removed[0] in 0.995f..1f)
        assertEquals(0.1f, removed[1], 0.02f)
        assertEquals(0f, VocalTuning(cleanup = 0).cleanupAmount, 0f)
        assertEquals(4f, VocalTuning(cleanup = 100).cleanupAmount, 1e-6f)
    }

    /**
     * A song on the phone as media3 plays it: loaded up to 50 seconds past the
     * position, then not again before one second is left, unless [follow] keeps
     * loading ahead of the separation. Returns the seconds heard of [seconds].
     */
    private fun heardOfLocalSong(seconds: Int, follow: Boolean, sinkNeedsDecoder: Boolean = false): Int {
        val rate = 44_100
        val jobs = ArrayDeque<Runnable>()
        val stream = VocalStream(rate, 1, false, { _, vocals -> vocals.fill(0f) }, { jobs.addLast(it) }, { -1f }, ahead = { 6 })
        val readAhead = VocalReadAhead()
        var taken = 0L
        var written = 0L
        readAhead.add { (taken - written) * 1_000_000 / rate }
        var loaded = 0L
        var loading = true
        val end = seconds * rate.toLong()
        val second = ByteBuffer.allocate(rate * 2)
        val out = ByteBuffer.allocate(rate * 2)
        repeat(seconds * 3) {
            val buffered = (loaded - written) * 1_000_000 / rate
            if (buffered < 1_000_000) loading = true else if (buffered >= 50_000_000) loading = false
            if (loading || follow && VocalReadAhead.runsShort(buffered, readAhead.heldUs)) loaded = minOf(end, loaded + 10 * rate)
            var fed = false
            while (taken < loaded) {
                second.clear()
                second.limit(minOf(rate.toLong(), loaded - taken).toInt() * 2)
                val frames = stream.write(second)
                if (frames == 0) break
                fed = true
                taken += frames
            }
            if (taken == end) stream.endOfInput()
            while (jobs.isNotEmpty()) jobs.removeFirst().run()
            if (fed || !sinkNeedsDecoder || taken == end) {
                out.clear()
                written += stream.read(out, rate)
            }
        }
        return (written / rate).toInt()
    }

    @Test
    fun aLocalSongPlaysToItsEndWithManyWindowsAhead() {
        assertEquals("loading follows the separation", 180, heardOfLocalSong(180, follow = true))
        assertTrue("media3's own rule stops it", heardOfLocalSong(180, follow = false) < 180)
        assertTrue(VocalReadAhead.runsShort(bufferedUs = 36_000_000, heldUs = 34_000_000))
        assertTrue("nothing changes without separation", !VocalReadAhead.runsShort(bufferedUs = 0, heldUs = 0))
    }

    @Test
    fun aNewRevisionIsHeardInTheWindowsThatHaveNotPlayed() {
        val jobs = ArrayDeque<Runnable>()
        var revision = 0
        var level = 0f
        val input = pcm16(tone(44_100 * 21, 44_100, 330.0, 660.0))
        val stream = VocalStream(
            44_100, 2, false,
            { stereo, vocals -> for (i in stereo.indices) vocals[i] = level * stereo[i] },
            { jobs.addLast(it) }, { -1f },
            ahead = { 2 }, revision = { revision },
        )
        while (input.hasRemaining() && stream.write(input) > 0) Unit
        while (jobs.isNotEmpty()) jobs.removeFirst().run()
        val chunk = ByteBuffer.allocate(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
        fun peak(frames: Int): Int {
            var peak = 0
            var read = 0
            while (read < frames) {
                chunk.clear()
                val count = stream.read(chunk, 4096)
                if (count == 0) break
                read += count
                chunk.flip()
                while (chunk.hasRemaining()) peak = maxOf(peak, abs(chunk.short.toInt()))
            }
            return peak
        }
        assertTrue(peak(44_100) > 1_000)
        level = 1f
        revision++
        assertTrue("the window being heard stays", peak(44_100) > 1_000)
        assertTrue(jobs.isNotEmpty())
        while (jobs.isNotEmpty()) jobs.removeFirst().run()
        peak(44_100 * 4)
        assertTrue("the next one has the new vocals", peak(44_100 * 2) < 50)
    }

    @Test
    fun tuningIsClampedAndKeepsWhatIsNotGiven() {
        val tuning = VocalTuning.from(mapOf("maxLoad" to 500, "overlapMs" to 1, "ahead" to 0, "hold" to false))
        assertEquals(VocalTuning(maxLoad = 95, overlapMs = 250, ahead = 1, hold = false), tuning)
        assertEquals(tuning, VocalTuning.from(tuning.toMap()))
        assertEquals(tuning.copy(cleanup = 100), VocalTuning.from(mapOf("cleanup" to 120), tuning))
        val chosen = tuning.copy(model = VocalModelKind.LIGHT, processor = VocalProcessor.GPU)
        assertEquals(chosen, VocalTuning.from(chosen.toMap()))
        assertEquals(chosen, VocalTuning.from(mapOf("hold" to false, "model" to "gone", "processor" to "gone"), chosen))
        assertEquals(null, VocalTuning.from(mapOf("model" to "auto"), chosen).model)
        assertEquals(4, VocalTuning().threads(10))
        assertEquals(2, VocalTuning().threads(2))
        assertEquals(6, VocalTuning(cpuThreads = 6).threads(10))
        assertEquals(8, VocalTuning(cpuThreads = 12).threads(8))
    }
}
