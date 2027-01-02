import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:mornye/services/desktop_vocals.dart';
import 'package:mornye/services/playback_deck.dart';
import 'package:mornye/services/song_parts.dart';
import 'package:mornye/utils/logger.dart';

final _log = AppLogger('VocalSeparation');

/// What the user adjusts to fit separation to the device. The native
/// `VocalTuning` keeps it and holds the same defaults and ranges.
@immutable
class VocalTuning {
  const VocalTuning({
    this.model = automatic,
    this.processor = automatic,
    this.maxLoad = 60,
    this.overlapMs = 1000,
    this.ahead = 1,
    this.hold = true,
    this.cpuThreads = 0,
    this.cleanup = 30,
  });

  factory VocalTuning.fromMap(Map<Object?, Object?> map) {
    const defaults = VocalTuning();
    int number(String key, int fallback) =>
        (map[key] as num?)?.toInt() ?? fallback;
    return VocalTuning(
      model: map['model'] as String? ?? defaults.model,
      processor: map['processor'] as String? ?? defaults.processor,
      maxLoad: number('maxLoad', defaults.maxLoad),
      overlapMs: number('overlapMs', defaults.overlapMs),
      ahead: number('ahead', defaults.ahead),
      hold: map['hold'] as bool? ?? defaults.hold,
      cpuThreads: number('cpuThreads', defaults.cpuThreads),
      cleanup: number('cleanup', defaults.cleanup),
    );
  }

  static const automatic = 'auto';

  /// The model to use: [automatic], `quality` (60 MB) or `light` (30 MB).
  final String model;

  /// Where it should run: [automatic], `npu`, `gpu` or `cpu`.
  final String processor;

  /// The share of the song's time separation may take, in percent; the best
  /// sounding model that stays below it is used when [model] is automatic.
  final int maxLoad;

  /// How long two separated parts fade into each other.
  final int overlapMs;

  /// Parts ready before playback starts or resumes.
  final int ahead;

  /// Whether playback waits for late vocals instead of playing the original.
  final bool hold;

  /// CPU threads of the model; 0 picks them for the device.
  final int cpuThreads;

  /// How hard the remains of the removed part are taken out, in percent.
  final int cleanup;

  VocalTuning copyWith({
    String? model,
    String? processor,
    int? maxLoad,
    int? overlapMs,
    int? ahead,
    bool? hold,
    int? cpuThreads,
    int? cleanup,
  }) => VocalTuning(
    model: model ?? this.model,
    processor: processor ?? this.processor,
    maxLoad: maxLoad ?? this.maxLoad,
    overlapMs: overlapMs ?? this.overlapMs,
    ahead: ahead ?? this.ahead,
    hold: hold ?? this.hold,
    cpuThreads: cpuThreads ?? this.cpuThreads,
    cleanup: cleanup ?? this.cleanup,
  );

  Map<String, Object> toMap() => {
    'model': model,
    'processor': processor,
    'maxLoad': maxLoad,
    'overlapMs': overlapMs,
    'ahead': ahead,
    'hold': hold,
    'cpuThreads': cpuThreads,
    'cleanup': cleanup,
  };

  @override
  bool operator ==(Object other) =>
      other is VocalTuning && mapEquals(toMap(), other.toMap());

  @override
  int get hashCode => Object.hash(
    model,
    processor,
    maxLoad,
    overlapMs,
    ahead,
    hold,
    cpuThreads,
    cleanup,
  );
}

/// The state of on-device vocal separation (`VocalSeparation` on Android,
/// `windows/vocals` on Windows).
@immutable
class VocalSeparationState {
  const VocalSeparationState({
    this.ready = false,
    this.installed = false,
    this.preparing = false,
    this.adjusting = false,
    this.downloading,
    this.error,
    this.mix = 0,
    this.formatSupported,
    this.active = false,
    this.backend,
    this.model,
    this.windowMs = 0,
    this.stepMs = 0,
    this.maxOverlapMs = 2000,
    this.processors = const [],
    this.times = const {},
    this.cores = 1,
    this.tuning = const VocalTuning(),
  });

  factory VocalSeparationState.fromMap(Map<Object?, Object?> map) =>
      VocalSeparationState(
        ready: map['ready'] == true,
        installed: map['installed'] == true,
        preparing: map['preparing'] == true,
        adjusting: map['adjusting'] == true,
        downloading: (map['downloading'] as num?)?.toDouble(),
        error: map['error'] as String?,
        mix: (map['mix'] as num?)?.toInt() ?? 0,
        formatSupported: map['formatSupported'] as bool?,
        active: map['active'] == true,
        backend: map['backend'] as String?,
        model: map['model'] as String?,
        windowMs: (map['windowMs'] as num?)?.toInt() ?? 0,
        stepMs: (map['stepMs'] as num?)?.toInt() ?? 0,
        maxOverlapMs: (map['maxOverlapMs'] as num?)?.toInt() ?? 2000,
        processors: [...?(map['processors'] as List?)?.whereType<String>()],
        times: {
          for (final MapEntry(:key, :value)
              in (map['times'] as Map<Object?, Object?>? ?? const {}).entries)
            if (key is String && value is num) key: value.toInt(),
        },
        cores: (map['cores'] as num?)?.toInt() ?? 1,
        tuning: VocalTuning.fromMap(
          map['tuning'] as Map<Object?, Object?>? ?? const {},
        ),
      );

  /// The model is open and players can separate.
  final bool ready;

  /// A model is on this device, so opening it needs no download.
  final bool installed;
  final bool preparing;

  /// The open model is being timed again or replaced while songs play on.
  final bool adjusting;

  /// Download fraction, 0 to 1; null while nothing downloads.
  final double? downloading;
  final String? error;

  /// -100 (vocals removed) to 100 (accompaniment removed); 0 is the original.
  final int mix;

  /// Whether the last song format can be separated; null before any song.
  final bool? formatSupported;

  /// Whether a player is separating now.
  final bool active;

  /// Where the model runs, such as `cpu`, `xnnpack` or `webgpu-gpu`.
  final String? backend;

  /// The model in use: `quality`, or `light` on devices too slow for it.
  final String? model;

  /// How long separating one part takes now; 0 before any.
  final int windowMs;

  /// How much of the song one part covers.
  final int stepMs;

  /// The longest [VocalTuning.overlapMs] here.
  final int maxOverlapMs;

  /// What [VocalTuning.processor] may be on this device.
  final List<String> processors;

  /// How long one part took each tested backend with the open model, in
  /// milliseconds by [backend] id; negative for one that failed the test or
  /// did not fit in the free memory.
  final Map<String, int> times;

  /// The device's CPU cores.
  final int cores;
  final VocalTuning tuning;

  /// The share of the song's time separation takes, in percent; null before
  /// any part was separated. Above 100 the device cannot keep up.
  int? get load =>
      windowMs <= 0 || stepMs <= 0 ? null : (100 * windowMs / stepMs).round();
}

/// Drives vocal separation over `com.zarz.mornye/vocal_separation`
/// (Android) or the app's own library (Windows); [available] is false elsewhere.
class VocalSeparation {
  VocalSeparation._();

  static const _channel = MethodChannel('com.zarz.mornye/vocal_separation');

  static bool get available =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.android ||
          defaultTargetPlatform == TargetPlatform.windows);

  static Future<Map<Object?, Object?>> _invoke(
    String method, [
    Map<String, Object> arguments = const {},
  ]) async {
    if (defaultTargetPlatform == TargetPlatform.windows) {
      return DesktopVocals.invoke(method, arguments);
    }
    return await _channel.invokeMapMethod<Object?, Object?>(
          method,
          arguments.isEmpty ? null : arguments,
        ) ??
        const {};
  }

  static Future<VocalSeparationState> state() async =>
      VocalSeparationState.fromMap(await _invoke('state'));

  /// Downloads and opens the model; completes when it is ready or failed.
  static Future<VocalSeparationState> prepare() async =>
      VocalSeparationState.fromMap(await _invoke('prepare'));

  /// Saves [tuning]. A changed overlap reloads the playing song, whose parts
  /// are already cut; the rest applies as it plays.
  static Future<VocalSeparationState> setTuning(
    VocalTuning tuning, {
    required VocalTuning from,
  }) async {
    final map = await _invoke('setTuning', tuning.toMap());
    _reloadFor(tuning, from);
    return VocalSeparationState.fromMap(map);
  }

  /// Tests every processor again and sets the tuning to what fits this
  /// device now; completes when that is in use.
  static Future<VocalSeparationState> measure({
    required VocalTuning from,
  }) async {
    final state = VocalSeparationState.fromMap(await _invoke('measure'));
    _reloadFor(state.tuning, from);
    return state;
  }

  static void _reloadFor(VocalTuning tuning, VocalTuning from) {
    if (tuning.overlapMs != from.overlapMs && playbackVocalSeparation.value) {
      playbackVocalSeparationRevision.value++;
    }
  }

  /// Sets the mix, then loads the playing song again through the separation
  /// (or without it): on media3 on Android, as a `vocals` stream on Windows.
  ///
  /// Only one of this and the song mixer changes a song: the one used last
  /// puts the other back to the whole song.
  static Future<void> setMix(int mix) async {
    final clamped = mix.clamp(-100, 100);
    playbackSongLevels.removeListener(_songLevelsChanged);
    if (clamped != 0) {
      playbackSongLevels
        ..value = SongLevels.whole
        ..addListener(_songLevelsChanged);
    }
    await _invoke('setMix', {'mix': clamped});
    playbackVocalSeparation.value =
        clamped != 0 && playbackSongLevels.value == SongLevels.whole;
  }

  static void _songLevelsChanged() {
    if (playbackSongLevels.value == SongLevels.whole) return;
    unawaited(
      setMix(0).catchError((Object error) {
        _log.w('The vocals stay changed: $error');
      }),
    );
  }
}
