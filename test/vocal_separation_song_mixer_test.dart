import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mornye/services/playback_deck.dart';
import 'package:mornye/services/song_parts.dart';
import 'package:mornye/services/vocal_separation.dart';

const _channel = MethodChannel('com.zarz.mornye/vocal_separation');
const _quietDrums = SongLevels(drums: 0.2);

/// Vocal separation and the song mixer both take the song apart, so only one
/// of them may change it.
void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  final mixes = <int>[];
  Object? failure;

  setUp(() {
    debugDefaultTargetPlatformOverride = TargetPlatform.android;
    mixes.clear();
    failure = null;
    playbackSongPartsModel.value = '/models/parts.onnx';
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(_channel, (call) async {
          if (call.method == 'setMix') {
            if (failure case final error?) throw error;
            mixes.add((call.arguments as Map)['mix'] as int);
          }
          return <Object?, Object?>{};
        });
  });

  tearDown(() async {
    failure = null;
    await VocalSeparation.setMix(0);
    playbackSongLevels.value = SongLevels.whole;
    playbackSongLevelsArmed.value = false;
    playbackSongPartsModel.value = null;
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(_channel, null);
    debugDefaultTargetPlatformOverride = null;
  });

  test('changing the vocals puts the mixer back to the whole song', () async {
    playbackSongLevels.value = _quietDrums;
    await VocalSeparation.setMix(-100);
    expect(playbackSongLevels.value, SongLevels.whole);
    expect(playbackVocalSeparation.value, isTrue);
  });

  test('moving a fader turns the vocal separation off', () async {
    await VocalSeparation.setMix(40);
    playbackSongLevels.value = _quietDrums;
    await pumpEventQueue();
    expect(mixes, [40, 0]);
    expect(playbackVocalSeparation.value, isFalse);
    expect(currentSongPartsOrder().levels, _quietDrums);
  });

  test('a fader moved while the vocals are still changing wins', () async {
    final changing = VocalSeparation.setMix(40);
    playbackSongLevels.value = _quietDrums;
    await changing;
    await pumpEventQueue();
    expect(mixes, [40, 0]);
    expect(playbackVocalSeparation.value, isFalse);
  });

  test('an open mixer leaves a song with changed vocals whole', () async {
    playbackSongLevelsArmed.value = true;
    expect(currentSongPartsOrder().armed, isTrue);
    await VocalSeparation.setMix(-50);
    expect(currentSongPartsOrder(), (
      levels: SongLevels.whole,
      armed: false,
      model: '/models/parts.onnx',
    ));
    await VocalSeparation.setMix(0);
    expect(currentSongPartsOrder().armed, isTrue);
  });

  test('the mixer alone never asks for the separation', () async {
    playbackSongLevels.value = _quietDrums;
    await pumpEventQueue();
    expect(mixes, isEmpty);
  });

  test('a separation that cannot be turned off stays on', () async {
    await VocalSeparation.setMix(40);
    failure = PlatformException(code: 'gone');
    playbackSongLevels.value = _quietDrums;
    await pumpEventQueue();
    expect(playbackVocalSeparation.value, isTrue);
    expect(currentSongPartsOrder().levels, SongLevels.whole);
  });
}
