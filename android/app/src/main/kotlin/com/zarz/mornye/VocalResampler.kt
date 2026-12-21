package com.zarz.mornye

import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.sin

/**
 * Converts one block of interleaved stereo PCM between two sample rates with
 * a polyphase windowed-sinc filter (Blackman window). Used to bring a song's
 * rate to the model's 44.1 kHz and the separated vocals back again. Block
 * edges hold the nearest sample, which the window crossfade hides.
 */
internal class VocalResampler(private val sourceRate: Int, private val targetRate: Int) {
    private val phases: Int
    private val sourceStep: Int
    private val radius: Int
    private val taps: Int
    private val coefficients: FloatArray

    init {
        require(sourceRate > 0 && targetRate > 0) { "Sample rates must be positive" }
        val divisor = gcd(sourceRate, targetRate)
        phases = targetRate / divisor
        sourceStep = sourceRate / divisor
        if (sourceRate == targetRate) {
            radius = 0
            taps = 1
            coefficients = floatArrayOf(1f)
        } else {
            // Cut off below the lower Nyquist frequency.
            val bandwidth = minOf(1.0, targetRate.toDouble() / sourceRate) * CUTOFF
            radius = ceil(BASE_RADIUS / bandwidth).toInt()
            taps = 2 * radius
            coefficients = FloatArray(phases * taps)
            for (phase in 0 until phases) {
                val fraction = phase.toDouble() / phases
                var sum = 0.0
                for (tap in 0 until taps) {
                    val distance = (tap - radius + 1) - fraction
                    val value = sinc(distance * bandwidth) * bandwidth * blackman(distance / (radius + 1))
                    coefficients[phase * taps + tap] = value.toFloat()
                    sum += value
                }
                // Unity gain at DC for every phase.
                for (tap in 0 until taps) coefficients[phase * taps + tap] = (coefficients[phase * taps + tap] / sum).toFloat()
            }
        }
    }

    /** Fills all of [output] from [input], both interleaved stereo. */
    fun resample(input: FloatArray, output: FloatArray) {
        val inputFrames = input.size / 2
        val outputFrames = output.size / 2
        if (taps == 1) {
            input.copyInto(output, 0, 0, minOf(input.size, output.size))
            if (output.size > input.size) output.fill(0f, input.size)
            return
        }
        for (frame in 0 until outputFrames) {
            // Source position frame * sourceRate / targetRate = whole + phase / phases.
            val scaled = frame.toLong() * sourceStep
            val whole = (scaled / phases).toInt()
            val phase = (scaled % phases).toInt()
            val base = phase * taps
            var left = 0f
            var right = 0f
            val first = whole - radius + 1
            for (tap in 0 until taps) {
                var source = first + tap
                if (source < 0) source = 0 else if (source >= inputFrames) source = inputFrames - 1
                val c = coefficients[base + tap]
                left += input[2 * source] * c
                right += input[2 * source + 1] * c
            }
            output[2 * frame] = left
            output[2 * frame + 1] = right
        }
    }

    companion object {
        /** Taps on each side at full bandwidth: the passband reaches about 18 kHz from 48 kHz. */
        private const val BASE_RADIUS = 24
        private const val CUTOFF = 0.92

        fun gcd(a: Int, b: Int): Int {
            var x = a
            var y = b
            while (y != 0) {
                val t = x % y
                x = y
                y = t
            }
            return x
        }

        private fun sinc(x: Double): Double = if (x == 0.0) 1.0 else sin(PI * x) / (PI * x)

        /** Blackman window over [-1, 1]. */
        private fun blackman(x: Double): Double {
            if (x <= -1.0 || x >= 1.0) return 0.0
            val t = (x + 1.0) / 2.0
            return 0.42 - 0.5 * cos(2 * PI * t) + 0.08 * cos(4 * PI * t)
        }
    }
}
