package com.zarz.mornye

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * The short-time Fourier transform the UVR MDX-Net models were trained on:
 * `torch.stft(n_fft = [fftSize], hop_length = 1024,
 * window = hann(periodic), center = true)` with reflect padding, keeping the
 * lowest [bins] bins of [TIME_STEPS] frames (the whole band below Nyquist
 * for the default model).
 *
 * The model tensor is `[1, 4, bins, TIME_STEPS]`: left real, left imaginary,
 * right real, right imaginary. Both stereo channels share one complex FFT
 * (left in the real part, right in the imaginary part).
 *
 * Pure Kotlin so the JVM unit tests run it. An instance keeps scratch space
 * and belongs to one thread.
 */
internal class VocalSpectrum(val fftSize: Int = FFT_SIZE, val bins: Int = BINS) {
    /** The power-of-two part of [fftSize], transformed with radix 2. */
    private val radix2Size = fftSize and -fftSize

    /** The odd factor of [fftSize], combined with a direct DFT. */
    private val radix = fftSize / radix2Size

    init {
        require(radix2Size >= 2 && radix in 1..7) { "FFT size must be a power of two times 1, 3, 5 or 7" }
        require(bins in SILENT_BINS + 1..fftSize / 2) { "Bins must fit the FFT" }
    }

    val plane = bins * TIME_STEPS
    val tensorSize = 4 * plane

    private val re = FloatArray(fftSize)
    private val im = FloatArray(fftSize)
    private val subRe = FloatArray(fftSize)
    private val subIm = FloatArray(fftSize)
    private val termRe = FloatArray(radix)
    private val termIm = FloatArray(radix)

    private val cosTable = FloatArray(fftSize) { cos(2 * PI * it / fftSize).toFloat() }
    private val sinTable = FloatArray(fftSize) { sin(2 * PI * it / fftSize).toFloat() }
    private val window = FloatArray(fftSize) { (0.5 - 0.5 * cos(2 * PI * it / fftSize)).toFloat() }
    private val bitReversed = run {
        val bits = Integer.numberOfTrailingZeros(radix2Size)
        IntArray(radix2Size) { Integer.reverse(it) ushr (Int.SIZE_BITS - bits) }
    }

    /** 1 / (N * sum of squared windows) at each output frame. */
    private val envelope: FloatArray = run {
        val power = DoubleArray(FRAMES)
        for (frame in 0 until TIME_STEPS) {
            val start = frame * HOP - fftSize / 2
            for (n in 0 until fftSize) {
                val position = start + n
                if (position in 0 until FRAMES) power[position] += (window[n] * window[n]).toDouble()
            }
        }
        FloatArray(FRAMES) { (1.0 / (fftSize * power[it])).toFloat() }
    }

    /**
     * Bins of the full FFT the model does not see: DC and the two lowest with
     * their mirrors, and everything from [bins] up to its mirror (Nyquist only
     * when the model covers the whole band).
     */
    private val outsideBins = buildList {
        for (bin in 0 until SILENT_BINS) {
            add(bin)
            if (bin != 0) add(fftSize - bin)
        }
        for (bin in bins..fftSize - bins) add(bin)
    }.toIntArray()

    /** The bins the model never sees, kept from the last [forward] for [inverse]. */
    private val outsideRe = FloatArray(TIME_STEPS * outsideBins.size)
    private val outsideIm = FloatArray(TIME_STEPS * outsideBins.size)

    /** [stereo] is [FRAMES] interleaved stereo frames; [tensor] is [tensorSize]. */
    fun forward(stereo: FloatArray, tensor: FloatArray) {
        require(stereo.size == FRAMES * 2 && tensor.size == tensorSize) { "Expected one model window" }
        for (frame in 0 until TIME_STEPS) {
            val start = frame * HOP - fftSize / 2
            for (n in 0 until fftSize) {
                val source = 2 * reflect(start + n)
                val w = window[n]
                re[n] = stereo[source] * w
                im[n] = stereo[source + 1] * w
            }
            fft(re, im)
            val kept = frame * outsideBins.size
            for ((slot, bin) in outsideBins.withIndex()) {
                outsideRe[kept + slot] = re[bin]
                outsideIm[kept + slot] = im[bin]
            }
            for (bin in 0 until bins) {
                val index = bin * TIME_STEPS + frame
                if (bin < SILENT_BINS) {
                    tensor[index] = 0f
                    tensor[plane + index] = 0f
                    tensor[2 * plane + index] = 0f
                    tensor[3 * plane + index] = 0f
                    continue
                }
                val mirror = fftSize - bin
                tensor[index] = 0.5f * (re[bin] + re[mirror])
                tensor[plane + index] = 0.5f * (im[bin] - im[mirror])
                tensor[2 * plane + index] = 0.5f * (im[bin] + im[mirror])
                tensor[3 * plane + index] = 0.5f * (re[mirror] - re[bin])
            }
        }
    }

    /**
     * Inverse transform with overlap-add of the model's output, scaled by
     * [gain]. The bins the model never sees (below 22 Hz, and any above
     * [bins]) belong to the accompaniment: [keepOutside] brings them back
     * unscaled from the last [forward]'s audio, for a model that returns the
     * accompaniment, and leaves them silent for one that returns the vocals.
     */
    fun inverse(tensor: FloatArray, stereo: FloatArray, gain: Float = 1f, keepOutside: Boolean = true) {
        require(stereo.size == FRAMES * 2 && tensor.size == tensorSize) { "Expected one model window" }
        stereo.fill(0f)
        for (frame in 0 until TIME_STEPS) {
            re.fill(0f)
            im.fill(0f)
            // Z[k] = L[k] + i R[k]; Z[N - k] = conj(L[k]) + i conj(R[k]).
            for (bin in 0 until bins) {
                val index = bin * TIME_STEPS + frame
                val lr = gain * tensor[index]
                val li = gain * tensor[plane + index]
                val rr = gain * tensor[2 * plane + index]
                val ri = gain * tensor[3 * plane + index]
                re[bin] = lr - ri
                im[bin] = li + rr
                if (bin != 0) {
                    val mirror = fftSize - bin
                    re[mirror] = lr + ri
                    im[mirror] = rr - li
                }
            }
            val kept = frame * outsideBins.size
            for ((slot, bin) in outsideBins.withIndex()) {
                re[bin] = if (keepOutside) outsideRe[kept + slot] else 0f
                im[bin] = if (keepOutside) outsideIm[kept + slot] else 0f
            }
            // IFFT(Z) = conj(FFT(conj(Z))) / N
            for (n in 0 until fftSize) im[n] = -im[n]
            fft(re, im)
            val start = frame * HOP - fftSize / 2
            for (n in 0 until fftSize) {
                val position = start + n
                if (position < 0 || position >= FRAMES) continue
                val w = window[n]
                stereo[2 * position] += re[n] * w
                stereo[2 * position + 1] -= im[n] * w
            }
        }
        for (frame in 0 until FRAMES) {
            val scale = envelope[frame]
            stereo[2 * frame] *= scale
            stereo[2 * frame + 1] *= scale
        }
    }

    /**
     * In-place complex FFT of [fftSize] = [radix] x [radix2Size] points: radix-2
     * transforms of the [radix] sequences x[radix * m + r], combined with a
     * direct DFT of [radix] points (decimation in time).
     */
    private fun fft(real: FloatArray, imaginary: FloatArray) {
        for (residue in 0 until radix) {
            val offset = residue * radix2Size
            for (m in 0 until radix2Size) {
                val target = offset + bitReversed[m]
                subRe[target] = real[radix * m + residue]
                subIm[target] = imaginary[radix * m + residue]
            }
            radix2(subRe, subIm, offset)
        }
        if (radix == 1) {
            subRe.copyInto(real)
            subIm.copyInto(imaginary)
            return
        }
        // X[k + j * M] = sum_r W_N^(r k) F_r[k] * W_N^(r j M)
        for (k in 0 until radix2Size) {
            for (r in 0 until radix) {
                val fr = subRe[r * radix2Size + k]
                val fi = subIm[r * radix2Size + k]
                val t = (r * k) % fftSize
                // twiddle e^(-i 2pi t / N) = cos - i sin
                termRe[r] = fr * cosTable[t] + fi * sinTable[t]
                termIm[r] = fi * cosTable[t] - fr * sinTable[t]
            }
            for (j in 0 until radix) {
                var sumRe = 0f
                var sumIm = 0f
                for (r in 0 until radix) {
                    val t = (r * j * radix2Size) % fftSize
                    val c = cosTable[t]
                    val s = sinTable[t]
                    sumRe += termRe[r] * c + termIm[r] * s
                    sumIm += termIm[r] * c - termRe[r] * s
                }
                real[k + j * radix2Size] = sumRe
                imaginary[k + j * radix2Size] = sumIm
            }
        }
    }

    /** Iterative radix-2 butterflies over bit-reversed input at [offset]. */
    private fun radix2(real: FloatArray, imaginary: FloatArray, offset: Int) {
        var size = 2
        while (size <= radix2Size) {
            val half = size / 2
            val stride = fftSize / size
            var block = 0
            while (block < radix2Size) {
                for (j in 0 until half) {
                    val t = j * stride
                    val c = cosTable[t]
                    val s = sinTable[t]
                    val low = offset + block + j
                    val high = low + half
                    // twiddle e^(-i 2pi j / size) = c - i s
                    val hr = real[high] * c + imaginary[high] * s
                    val hi = imaginary[high] * c - real[high] * s
                    real[high] = real[low] - hr
                    imaginary[high] = imaginary[low] - hi
                    real[low] += hr
                    imaginary[low] += hi
                }
                block += size
            }
            size *= 2
        }
    }

    companion object {
        /** The default model's FFT: 5 x 1024 points. */
        const val FFT_SIZE = 5120
        const val HOP = 1024

        /** The default model's bins: all of them below Nyquist. */
        const val BINS = 2560
        const val TIME_STEPS = 256

        /** Frames in one model window: about 5.9 seconds at 44.1 kHz. */
        const val FRAMES = (TIME_STEPS - 1) * HOP
        const val MODEL_RATE = 44_100

        /** The model ignores DC and the two lowest bins. */
        private const val SILENT_BINS = 3

        private fun reflect(position: Int): Int = when {
            position < 0 -> -position
            position >= FRAMES -> 2 * FRAMES - 2 - position
            else -> position
        }
    }
}

/**
 * Takes the remains of the removed part out of the kept one: a bin where the
 * removed part is louder keeps less of the rest, as a Wiener filter would.
 * [mixture] and [vocals] are the spectra of the song and of the separated
 * vocals; [vocals] changes in place to the vocals to take out of the song, or
 * with [keepVocals] to the ones to play. [amount] is how many times the
 * removed part's power weighs against the kept one's.
 *
 * Both have to be spectra of audio, not the model's own output: its frames
 * disagree where they overlap, which cancels out in the audio, and a filter
 * on them would bring that noise back.
 */
internal fun cleanResidue(mixture: FloatArray, vocals: FloatArray, keepVocals: Boolean, amount: Float) {
    require(mixture.size == vocals.size && vocals.size % 4 == 0) { "Expected two model tensors" }
    val plane = vocals.size / 4
    for (channel in 0..1) {
        val real = 2 * channel * plane
        val imaginary = real + plane
        for (i in 0 until plane) {
            val vr = vocals[real + i]
            val vi = vocals[imaginary + i]
            val br = mixture[real + i] - vr
            val bi = mixture[imaginary + i] - vi
            val vocalPower = vr * vr + vi * vi
            val backingPower = br * br + bi * bi
            val kept = if (keepVocals) vocalPower else backingPower
            val removed = if (keepVocals) backingPower else vocalPower
            val mask = if (kept <= 0f) 1f else kept / (kept + amount * removed)
            vocals[real + i] = if (keepVocals) vr * mask else vr + br * (1f - mask)
            vocals[imaginary + i] = if (keepVocals) vi * mask else vi + bi * (1f - mask)
        }
    }
}
