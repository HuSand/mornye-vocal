import 'dart:io';

import 'package:device_info_plus/device_info_plus.dart';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:mornye/services/pcm_analysis.dart';
import 'package:mornye/services/verified_download.dart';
import 'package:mornye/utils/android_tv.dart';
import 'package:mornye/utils/logger.dart';
import 'package:path_provider/path_provider.dart';

final _log = AppLogger('SongPartsModel');

/// HTDemucs, the network that tells the parts of a song apart (MIT).
final PinnedFile songPartsModelFile = (
  url: Uri.parse(
    'https://huggingface.co/adefossez/HTDemucs/resolve/'
    'cbc8a9b1a87023b7fd74e7b3412e6321c0eab003/955717e8.safetensors',
  ),
  size: 84025440,
  checksum: 'd9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd',
);

/// The model on this device, there only after an explicit download.
class SongPartsModelStore {
  SongPartsModelStore({Future<Directory> Function()? root})
    : _root = root ?? getApplicationSupportDirectory;

  static const _name = 'htdemucs.safetensors';

  final Future<Directory> Function() _root;
  late final Future<File> _file = _open();

  Future<File> _open() async {
    final root = (await _root()).path;
    final folder = Directory('$root/song_parts');
    await deletePartialDownloads(folder);
    await _deleteFormerModels(root);
    return File('${folder.path}/$_name');
  }

  /// Up to 5.6.1-vocal.2 this app had models of its own, which nothing uses
  /// any more: here on a computer, in the folder beside this one on a phone.
  static Future<void> _deleteFormerModels(String root) async {
    for (final path in [
      '$root/vocal_separation',
      '$root/../no_backup/vocal-separation',
    ]) {
      final folder = Directory(path);
      try {
        if (await folder.exists()) await folder.delete(recursive: true);
      } on FileSystemException catch (error) {
        _log.w('Left the former models: ${error.osError?.message}');
      }
    }
  }

  /// Where the model is; null while it is not here.
  Future<String?> installed() async {
    final file = await _file;
    return await file.exists() ? file.path : null;
  }

  Future<void> download(
    http.Client client,
    void Function(int received) progress,
  ) async => downloadPinnedFile(
    songPartsModelFile,
    await _file,
    client,
    progress: progress,
  );

  /// With what was made of it for the other processors of this device.
  Future<void> remove() async {
    final file = await _file;
    if (await file.exists()) await file.delete();
    final folder = file.parent;
    if (!await folder.exists()) return;
    await for (final entry in folder.list()) {
      if (entry is! File || !entry.uri.pathSegments.last.startsWith(_name)) {
        continue;
      }
      try {
        await entry.delete();
      } on FileSystemException catch (error) {
        // Windows keeps a file that a processor still holds for a moment.
        _log.w('Left a file of the model: ${error.osError?.message}');
      }
    }
  }
}

/// What this device can do with the model. A slow one is not refused: the
/// listener decides whether it is good enough.
class SongPartsBench {
  SongPartsBench({
    @visibleForTesting Future<double> Function()? guess,
    @visibleForTesting Future<int> Function()? memory,
  }) : _readMemory = memory ?? _memoryMiB {
    _guess = guess ?? _guessSpeed;
  }

  final Future<int> Function() _readMemory;
  late final Future<double> Function() _guess;

  /// Phones sold with 6 GB report a little less. With less than that the
  /// system closes the app.
  static const _memory = 5200;

  final _jobs = NativeAnalysisRequests();

  /// Whether the model can run here at all, however fast.
  Future<bool> fits() async {
    if (isAndroidTv) return false;
    try {
      // The engine guesses no speed where it cannot run.
      return await _readMemory() >= _memory && await _guess() > 0;
    } catch (error) {
      _log.w('Could not tell whether the model runs here: $error');
      return false;
    }
  }

  /// Runs the [model] once, which also finds the best processor for it.
  /// Throws when it does not run.
  Future<void> tryOut(String model) async {
    final speed = _speedOf(
      await _jobs.run('song-parts-speed', {
        'operation': 'measure_song_parts',
        'path': model,
      }),
    );
    _log.i('Takes songs apart ${speed.toStringAsFixed(1)} times as fast');
  }

  /// Runs the model on this processor from now on: `auto`, `npu`, `gpu` or
  /// `cpu`. A song that plays goes on with it from its next piece.
  Future<void> choose(String processor) async {
    try {
      await _jobs.run('song-parts-processor', {
        'operation': 'choose_song_parts_processor',
        'processor': processor,
      });
    } catch (error) {
      _log.w('Could not choose the processor: $error');
    }
  }

  Future<double> _guessSpeed() async => _speedOf(
    await _jobs.run('song-parts-guess', {'operation': 'guess_song_parts'}),
  );

  static double _speedOf(Map<String, dynamic> answer) =>
      (answer['speed'] as num?)?.toDouble() ?? 0;

  static Future<int> _memoryMiB() async {
    final info = DeviceInfoPlugin();
    if (Platform.isAndroid) return (await info.androidInfo).physicalRamSize;
    if (Platform.isIOS) return (await info.iosInfo).physicalRamSize;
    if (Platform.isMacOS) return (await info.macOsInfo).memorySize >> 20;
    if (Platform.isWindows) {
      return (await info.windowsInfo).systemMemoryInMegabytes;
    }
    final total = RegExp(
      r'MemTotal:\s+(\d+) kB',
    ).firstMatch(await File('/proc/meminfo').readAsString());
    return int.parse(total?.group(1) ?? '0') >> 10;
  }
}
