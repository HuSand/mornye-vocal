package com.zarz.mornye

import java.util.concurrent.CopyOnWriteArrayList

/**
 * How far the separation reads ahead of what is written to the sinks of one
 * player. With several windows ahead that is more than half a minute, which
 * the player's loading has to stay in front of (see [VocalLoadControl]).
 */
internal class VocalReadAhead {
    private val sinks = CopyOnWriteArrayList<() -> Long>()

    val heldUs get() = sinks.maxOfOrNull { it() } ?: 0L

    fun add(held: () -> Long) {
        sinks += held
    }

    companion object {
        /** Loaded beyond what the separation holds: the audio track's buffer, the decoder and the next read. */
        private const val MARGIN_US = 10_000_000L

        /** Whether [heldUs] of read audio leaves too little of the [bufferedUs] loaded past the position. */
        fun runsShort(bufferedUs: Long, heldUs: Long) = heldUs > 0 && bufferedUs < heldUs + MARGIN_US
    }
}
