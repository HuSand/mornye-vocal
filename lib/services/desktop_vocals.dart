import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:mornye/services/ffmpeg_desktop.dart';
import 'package:mornye/services/streaming/stream_relay.dart';
import 'package:mornye/utils/logger.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

final _log = AppLogger('DesktopVocals');

/// A song that the separation engine decodes and gives to mpv.
abstract interface class VocalStream {
  /// What mpv opens, with [vocalStreamOptions].
  String get address;

  /// Ends a wait for late vocals, so that mpv can seek.
  void interrupt();
  void close();
}

/// Opens [source] for separation, or returns null when it has to play
/// unchanged. Null where mpv does not play separated songs.
Future<VocalStream?> Function(String source)? openVocalStream =
    !kIsWeb && Platform.isWindows ? DesktopVocals.open : null;

const _scheme = 'vocals';

/// Whether [source] is a [VocalStream.address].
bool isVocalStream(String source) => source.startsWith('$_scheme://');

/// How mpv reads a separated song, which comes as a WAV file. The buffers are
/// small, since a change of the mix is heard behind them.
const vocalStreamOptions = {
  // media_kit loads a song from a playlist file, where mpv refuses addresses
  // that only the app knows.
  'load-unsafe-playlists': 'yes',
  'cache': 'no',
  'demuxer': 'lavf',
  'demuxer-lavf-format': 'wav',
  'demuxer-readahead-secs': '0.2',
  'stream-buffer-size': '16384',
};

typedef _Text = Int32 Function(Pointer<Uint8>, Int32);
typedef _TextDart = int Function(Pointer<Uint8>, int);
typedef _Id = Void Function(Int64);
typedef _IdDart = void Function(int);

/// The Windows engine of vocal separation (`windows/vocals`). It answers the
/// same calls with the same state as the Android `VocalSeparation`.
class DesktopVocals {
  DesktopVocals._(DynamicLibrary library)
    : _init = library
          .lookupFunction<
            Void Function(Pointer<Utf8>),
            void Function(Pointer<Utf8>)
          >('vocals_init'),
      _setFfmpeg = library
          .lookupFunction<
            Void Function(Pointer<Utf8>),
            void Function(Pointer<Utf8>)
          >('vocals_set_ffmpeg'),
      _prepare = library.lookupFunction<Int64 Function(), int Function()>(
        'vocals_prepare',
      ),
      _measure = library.lookupFunction<Int64 Function(), int Function()>(
        'vocals_measure',
      ),
      _finished = library
          .lookupFunction<Int32 Function(Int64), int Function(int)>(
            'vocals_finished',
          ),
      _setMix = library
          .lookupFunction<Void Function(Int32), void Function(int)>(
            'vocals_set_mix',
          ),
      _setTuning = library
          .lookupFunction<
            Void Function(
              Int32,
              Int32,
              Int32,
              Int32,
              Int32,
              Int32,
              Int32,
              Int32,
            ),
            void Function(int, int, int, int, int, int, int, int)
          >('vocals_set_tuning'),
      _state = library.lookupFunction<_Text, _TextDart>('vocals_state'),
      _takeLog = library.lookupFunction<_Text, _TextDart>('vocals_take_log'),
      _open = library
          .lookupFunction<
            Int64 Function(Pointer<Utf8>, Pointer<Utf8>),
            int Function(Pointer<Utf8>, Pointer<Utf8>)
          >('vocals_open'),
      _format = library
          .lookupFunction<
            Int32 Function(Int64, Pointer<Int32>, Pointer<Int64>),
            int Function(int, Pointer<Int32>, Pointer<Int64>)
          >('vocals_format'),
      _close = library.lookupFunction<_Id, _IdDart>('vocals_close'),
      _interrupt = library.lookupFunction<_Id, _IdDart>('vocals_interrupt'),
      _register = library
          .lookupFunction<
            Int32 Function(Pointer<Void>),
            int Function(Pointer<Void>)
          >('vocals_register');

  final void Function(Pointer<Utf8>) _init;
  final void Function(Pointer<Utf8>) _setFfmpeg;
  final int Function() _prepare;
  final int Function() _measure;
  final int Function(int) _finished;
  final void Function(int) _setMix;
  final void Function(int, int, int, int, int, int, int, int) _setTuning;
  final _TextDart _state;
  final _TextDart _takeLog;
  final int Function(Pointer<Utf8>, Pointer<Utf8>) _open;
  final int Function(int, Pointer<Int32>, Pointer<Int64>) _format;
  final _IdDart _close;
  final _IdDart _interrupt;
  final int Function(Pointer<Void>) _register;

  static const _libraryName = 'mornye_vocals.dll';
  static const _poll = Duration(milliseconds: 100);
  static const _openPoll = Duration(milliseconds: 20);
  static const _openTimeout = Duration(seconds: 15);

  /// As the engine numbers them.
  static const _models = ['auto', 'quality', 'light'];
  static const _processors = ['auto', 'cpu', 'gpu', 'npu'];

  static Future<DesktopVocals>? _shared;

  static Future<DesktopVocals> get _engine =>
      _shared ??= _load().onError((Object error, StackTrace stack) {
        _shared = null;
        Error.throwWithStackTrace(error, stack);
      });

  /// A library that is missing or does not fit is an [ArgumentError] in
  /// dart:ffi; callers expect the exception a failed channel gives.
  static DesktopVocals _bind() {
    try {
      return DesktopVocals._(DynamicLibrary.open(_libraryName));
    } on ArgumentError catch (error) {
      throw PlatformException(
        code: 'vocal_library_missing',
        message: '${error.message}',
      );
    }
  }

  static Future<DesktopVocals> _load() async {
    final engine = _bind();
    final support = await getApplicationSupportDirectory();
    final models = await Directory(
      p.join(support.path, 'vocal_separation'),
    ).create(recursive: true);
    final ffmpeg = (await DesktopFFmpegTools.shared).ffmpegPath;
    if (ffmpeg == null) {
      _log.w('ffmpeg is missing; songs cannot be separated');
    }
    using((arena) {
      engine._init(models.path.toNativeUtf8(allocator: arena));
      if (ffmpeg != null) {
        engine._setFfmpeg(ffmpeg.toNativeUtf8(allocator: arena));
      }
    });
    return engine;
  }

  /// The methods of the Android channel.
  static Future<Map<Object?, Object?>> invoke(
    String method, [
    Map<String, Object> arguments = const {},
  ]) async {
    final engine = await _engine;
    switch (method) {
      case 'prepare':
        await engine._complete(engine._prepare());
      case 'measure':
        await engine._complete(engine._measure());
      case 'setMix':
        engine._setMix(arguments['mix']! as int);
      case 'setTuning':
        engine._setTuning(
          _models.indexOf(arguments['model']! as String),
          _processors.indexOf(arguments['processor']! as String),
          arguments['maxLoad']! as int,
          arguments['overlapMs']! as int,
          arguments['ahead']! as int,
          arguments['hold'] == true ? 1 : 0,
          arguments['cpuThreads']! as int,
          arguments['cleanup']! as int,
        );
      case 'state':
        break;
      default:
        throw UnsupportedError(method);
    }
    engine._writeLog();
    return jsonDecode(_read(engine._state, 8192)) as Map<Object?, Object?>;
  }

  Future<void> _complete(int ticket) async {
    while (ticket != 0 && _finished(ticket) == 0) {
      await Future<void>.delayed(_poll);
    }
  }

  void _writeLog() {
    for (final line in const LineSplitter().convert(_read(_takeLog, 70000))) {
      _log.i(line);
    }
  }

  static String _read(_TextDart text, int capacity) => using((arena) {
    final buffer = arena<Uint8>(capacity);
    final length = text(buffer, capacity);
    return utf8.decode(
      buffer.asTypedList(length < capacity ? length : capacity - 1),
      allowMalformed: true,
    );
  });

  /// Lets the mpv at [handle] open [VocalStream.address].
  static Future<void> register(Pointer<Void> handle) async {
    final result = (await _engine)._register(handle);
    if (result != 0) throw StateError('mpv took no vocal streams: $result');
  }

  static Future<VocalStream?> open(String source) async {
    // A broadcast has no end, so it cannot be decoded ahead.
    if (StreamRelay.isLiveAddress(source)) return null;
    try {
      final engine = await _engine;
      final id = using(
        (arena) => engine._open(
          source.toNativeUtf8(allocator: arena),
          ''.toNativeUtf8(allocator: arena),
        ),
      );
      if (id == 0) return null;
      final ready = await engine._waitUntilReady(id);
      engine._writeLog();
      if (ready) return _DesktopVocalStream(engine, id);
      engine._close(id);
    } catch (error) {
      _log.w('A song plays with its vocals unchanged: $error');
    }
    return null;
  }

  Future<bool> _waitUntilReady(int id) async {
    final watch = Stopwatch()..start();
    final rate = calloc<Int32>();
    final frames = calloc<Int64>();
    try {
      while (watch.elapsed < _openTimeout) {
        switch (_format(id, rate, frames)) {
          case 0:
            await Future<void>.delayed(_openPoll);
          case 1:
            return true;
          case 2:
            _log.i('Only mono and stereo songs can be separated');
            return false;
          default:
            _log.w('The song could not be decoded for separation');
            return false;
        }
      }
      _log.w('Decoding a song for separation took too long');
      return false;
    } finally {
      calloc.free(rate);
      calloc.free(frames);
    }
  }
}

class _DesktopVocalStream implements VocalStream {
  _DesktopVocalStream(this._engine, this._id) : address = '$_scheme://$_id';

  final DesktopVocals _engine;
  final int _id;

  @override
  final String address;

  @override
  void interrupt() => _engine._interrupt(_id);

  @override
  void close() => _engine._close(_id);
}
