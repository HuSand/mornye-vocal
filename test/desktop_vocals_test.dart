import 'package:flutter_test/flutter_test.dart';
import 'package:mornye/models/equalizer_settings.dart';
import 'package:mornye/services/audio_route_info.dart';
import 'package:mornye/services/desktop_vocals.dart';
import 'package:mornye/services/media_kit_playback_deck.dart';
import 'package:mornye/services/playback_deck.dart';
import 'package:mornye/services/playback_equalizer.dart';

import 'support/fake_mpv_engine.dart';

class _FakeStream implements VocalStream {
  _FakeStream(this.address, this._calls);

  @override
  final String address;
  final List<List<String>> _calls;
  bool closed = false;

  @override
  void interrupt() => _calls.add(['interrupt', address]);

  @override
  void close() {
    closed = true;
    _calls.add(['close', address]);
  }
}

void main() {
  late FakeMpvEngine engine;
  late MediaKitPlaybackDeck deck;
  late List<_FakeStream> streams;
  late Set<String> unsupported;
  final original = openVocalStream;

  setUp(() {
    MediaKitPlaybackDeck.debugResetMissingFilters();
    playbackEqualizer.value = const EqualizerSettings();
    playbackVocalSeparation.value = true;
    playbackVocalSeparationBypassed.value = false;
    engine = FakeMpvEngine();
    streams = [];
    unsupported = {};
    openVocalStream = (source) async {
      if (unsupported.contains(source)) return null;
      final stream = _FakeStream(
        'vocals://${streams.length + 1}',
        engine.calls,
      );
      streams.add(stream);
      return stream;
    };
    deck = MediaKitPlaybackDeck(playerId: 'vocals-test', engine: engine);
  });

  tearDown(() async {
    await deck.dispose();
    openVocalStream = original;
    playbackVocalSeparation.value = false;
    playbackVocalSeparationBypassed.value = false;
    playbackExclusiveOutput.value = false;
    playbackExclusiveStatus.value = ExclusiveOutputStatus.pending;
  });

  List<String> opened() => [
    for (final call in engine.calls)
      if (call.first == 'open') call[1],
  ];

  test('only an address of the engine is a separated song', () {
    expect(isVocalStream('vocals://7'), isTrue);
    expect(isVocalStream('/music/vocals/7'), isFalse);
    expect(isVocalStream('https://example.com/vocals'), isFalse);
  });

  test('mpv accepts the address from the playlist media_kit writes', () {
    // Without this mpv plays nothing: "No protocol handler found".
    expect(vocalStreamOptions['load-unsafe-playlists'], 'yes');
  });

  test('plays the separated song while the vocals change', () async {
    await deck.setFileSource('/song.flac');
    expect(opened(), ['vocals://1']);
    expect(playbackVocalSeparationBypassed.value, isFalse);
  });

  test('plays the original file while the separation is off', () async {
    playbackVocalSeparation.value = false;
    await deck.setFileSource('/song.flac');
    expect(opened(), ['/song.flac']);
    expect(streams, isEmpty);
    expect(playbackVocalSeparationBypassed.value, isFalse);
  });

  test('a song that cannot be separated plays unchanged and says so', () async {
    unsupported.add('/surround.flac');
    await deck.setFileSource('/surround.flac');
    expect(opened(), ['/surround.flac']);
    expect(playbackVocalSeparationBypassed.value, isTrue);
    await deck.setFileSource('/song.flac');
    expect(playbackVocalSeparationBypassed.value, isFalse);
  });

  test('a wait for late vocals ends before mpv seeks or stops', () async {
    await deck.setFileSource('/song.flac');
    engine.calls.clear();
    await deck.seek(const Duration(seconds: 30));
    expect(engine.calls, [
      ['interrupt', 'vocals://1'],
      ['seek', '30000'],
    ]);
    engine.calls.clear();
    await deck.stop();
    expect(
      engine.calls,
      containsAllInOrder([
        ['interrupt', 'vocals://1'],
        ['stop'],
        ['close', 'vocals://1'],
      ]),
    );
  });

  test('the next song is separated too and replaces the first', () async {
    await deck.setFileSource('/first.flac');
    await deck.resume();
    await deck.queueNextSource('/second.flac', volume: 1, onStarted: () {});
    expect(engine.queuedSource, 'vocals://2');
    expect(streams[0].closed, isFalse);
    await engine.advance();
    expect(streams[0].closed, isTrue);
    expect(streams[1].closed, isFalse);
    await deck.stop();
    expect(streams[1].closed, isTrue);
  });

  test('a next song that plays unchanged is reported when it starts', () async {
    unsupported.add('/second.flac');
    await deck.setFileSource('/first.flac');
    await deck.resume();
    await deck.queueNextSource('/second.flac', volume: 1, onStarted: () {});
    expect(engine.queuedSource, '/second.flac');
    expect(playbackVocalSeparationBypassed.value, isFalse);
    await engine.advance();
    expect(playbackVocalSeparationBypassed.value, isTrue);
  });

  test('a cancelled or replaced next song is closed', () async {
    await deck.setFileSource('/first.flac');
    await deck.queueNextSource('/second.flac', volume: 1, onStarted: () {});
    await deck.queueNextSource('/third.flac', volume: 1, onStarted: () {});
    expect(streams[1].closed, isTrue);
    expect(streams[2].closed, isFalse);
    await deck.clearNextSource();
    expect(streams[2].closed, isTrue);
    expect(streams[0].closed, isFalse);
  });

  test('a load that is replaced while it opens leaves no stream', () async {
    final late = openVocalStream!;
    openVocalStream = (source) async {
      await Future<void>.delayed(const Duration(milliseconds: 20));
      return late(source);
    };
    final first = deck.setFileSource('/first.flac');
    await Future<void>.delayed(const Duration(milliseconds: 5));
    final second = deck.setFileSource('/second.flac');
    await Future.wait([first, second]);
    expect(opened(), hasLength(1));
    expect(streams.where((stream) => !stream.closed), hasLength(1));
  });

  test('a refused device plays the separated song through the mixer', () async {
    engine.refuseExclusive = true;
    playbackExclusiveOutput.value = true;
    await deck.configureOutput();
    await deck.setFileSource('/song.flac');
    await Future<void>.delayed(const Duration(milliseconds: 200));
    expect(playbackExclusiveStatus.value, ExclusiveOutputStatus.unavailable);
    expect(opened(), ['vocals://1', 'vocals://1']);
    expect(streams.single.closed, isFalse);
  });

  test('changed vocals are never called bit-perfect', () {
    expect(
      audioBitPerfectStatus(
        directActive: false,
        exclusiveActive: true,
        vocalsChanged: true,
      ),
      AudioBitPerfectStatus.processed,
    );
  });
}
