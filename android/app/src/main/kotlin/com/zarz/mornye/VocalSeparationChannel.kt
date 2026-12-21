package com.zarz.mornye

import android.content.Context
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

/**
 * `com.zarz.mornye/vocal_separation`:
 * - `state` returns [VocalSeparation.state];
 * - `prepare` downloads and opens the model, then returns the state;
 * - `setMix` takes `mix` in -100..100;
 * - `setTuning` takes any of [VocalTuning]'s values and returns the state;
 * - `measure` tests this phone again, fits the tuning to it, then returns the state.
 */
internal object VocalSeparationChannel {
    const val NAME = "com.zarz.mornye/vocal_separation"

    fun register(messenger: BinaryMessenger, context: Context): MethodChannel {
        val app = context.applicationContext
        VocalSeparation.attach(app)
        return MethodChannel(messenger, NAME).also { channel ->
            channel.setMethodCallHandler { call, result ->
                when (call.method) {
                    "state" -> result.success(VocalSeparation.state())
                    "prepare" -> VocalSeparation.prepare { result.success(VocalSeparation.state()) }
                    "setMix" -> {
                        val mix = call.argument<Number>("mix")
                        if (mix == null) {
                            result.error("invalid", "mix is required", null)
                        } else {
                            VocalSeparation.setMix(mix.toInt())
                            result.success(null)
                        }
                    }
                    "setTuning" -> {
                        val values = call.arguments as? Map<*, *> ?: emptyMap<Any, Any>()
                        VocalSeparation.setTuning(VocalTuning.from(values, VocalSeparation.tuning))
                        result.success(VocalSeparation.state())
                    }
                    "measure" -> VocalSeparation.measureAgain { result.success(VocalSeparation.state()) }
                    else -> result.notImplemented()
                }
            }
        }
    }
}
