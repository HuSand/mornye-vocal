import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:mornye/l10n/l10n.dart';
import 'package:mornye/services/playback_deck.dart';
import 'package:mornye/services/vocal_separation.dart';
import 'package:mornye/theme/app_theme.dart';
import 'package:mornye/theme/mornye_theme.dart';
import 'package:mornye/widgets/app_bottom_sheet.dart';
import 'package:mornye/widgets/app_slider.dart';
import 'package:mornye/widgets/vocal_separation_button.dart';

const _channel = MethodChannel('com.zarz.mornye/vocal_separation');

void main() {
  late Map<String, Object?> phone;
  late List<MethodCall> calls;
  Completer<void>? measuring;

  setUp(() {
    calls = [];
    measuring = null;
    phone = {
      'ready': true,
      'mix': -100,
      'active': true,
      'backend': 'qnn-npu',
      'model': 'quality',
      'windowMs': 246,
      'stepMs': 4921,
      'cores': 8,
      'processors': ['auto', 'npu', 'gpu', 'cpu'],
      'times': {'qnn-npu': 200, 'webgpu-gpu': 1900, 'cpu': 8300},
      'tuning': const VocalTuning().toMap(),
    };
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(_channel, (call) async {
          if (call.method != 'state') calls.add(call);
          if (call.method == 'setTuning') phone['tuning'] = call.arguments;
          if (call.method == 'prepare') phone['ready'] = true;
          if (call.method == 'measure') {
            phone['adjusting'] = true;
            await measuring?.future;
            phone['adjusting'] = false;
            phone['tuning'] = const VocalTuning(overlapMs: 500).toMap();
          }
          return {...phone};
        });
  });

  tearDown(() {
    playbackVocalSeparation.value = false;
    playbackVocalSeparationRevision.value = 0;
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(_channel, null);
  });

  // The sheet eases to its content's new height, and what is still outside it
  // takes no tap. Its progress bars never settle, so this pumps a fixed time.
  Future<void> resize(WidgetTester tester) async {
    for (var i = 0; i < 10; i++) {
      await tester.pump(const Duration(milliseconds: 50));
    }
  }

  Future<AppLocalizations> open(
    WidgetTester tester, {
    bool mornye = false,
  }) async {
    tester.view.physicalSize = const Size(360, 760);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      ProviderScope(
        child: MaterialApp(
          theme: mornye
              ? MornyeTheme.build(Brightness.light)
              : AppTheme.light(),
          localizationsDelegates: AppLocalizations.localizationsDelegates,
          supportedLocales: AppLocalizations.supportedLocales,
          home: Builder(
            builder: (context) => TextButton(
              onPressed: () => showVocalSeparationSheet(context),
              child: const Text('open'),
            ),
          ),
        ),
      ),
    );
    await tester.tap(find.text('open'));
    await tester.pump();
    await tester.pump(const Duration(seconds: 1));
    await resize(tester);
    return AppLocalizations.of(
      tester.element(find.byType(VocalSeparationSheet)),
    );
  }

  Future<void> tap(WidgetTester tester, Finder finder) async {
    // A button group draws a label more than once; scroll to one, tap the one shown.
    await tester.ensureVisible(finder.first);
    await tester.pump();
    await tester.tap(finder.hitTestable().first);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    await resize(tester);
  }

  final android = TargetPlatformVariant.only(TargetPlatform.android);

  for (final mornye in [false, true]) {
    testWidgets('the tuning opens under the mix, Mornye: $mornye', (
      tester,
    ) async {
      final l10n = await open(tester, mornye: mornye);
      // The title keeps clear of the sheet's top edge.
      final top = tester.getTopLeft(find.byType(AppBottomSheet)).dy;
      final title = find.text(l10n.vocalSeparationTitle);
      expect(tester.getTopLeft(title).dy - top, greaterThanOrEqualTo(24));
      // Only the leftovers slider is there before the section opens.
      expect(find.byType(AppSlider), findsOneWidget);
      expect(find.text(l10n.vocalTuningAutomatic), findsOneWidget);

      await tap(tester, find.text(l10n.vocalTuningTitle));
      // The CPU's slider stays away while the model runs on the NPU.
      expect(find.byType(AppSlider), findsNWidgets(4));
      expect(
        find.text(
          l10n.vocalTuningTimes('4.92', 'NPU 0.2 s, GPU 1.9 s, CPU 8.3 s'),
        ),
        findsOneWidget,
      );
      expect(
        find.text(l10n.vocalTuningLoad(l10n.vocalTuningModelQuality, 'NPU', 5)),
        findsOneWidget,
      );
      expect(find.text(l10n.vocalTuningTooSlow), findsNothing);
      expect(tester.takeException(), isNull);
    }, variant: android);
  }

  testWidgets('a model on the phone opens without asking', (tester) async {
    phone['ready'] = false;
    phone['installed'] = true;
    final l10n = await open(tester);
    expect(calls.map((call) => call.method), ['prepare']);
    expect(find.text(l10n.vocalSeparationPrepare), findsNothing);
    expect(find.text(l10n.vocalTuningTitle), findsOneWidget);
  }, variant: android);

  testWidgets('a download waits for the button', (tester) async {
    phone['ready'] = false;
    phone['installed'] = false;
    final l10n = await open(tester);
    expect(calls, isEmpty);
    await tap(tester, find.text(l10n.vocalSeparationPrepare));
    expect(calls.map((call) => call.method), ['prepare']);
  }, variant: android);

  testWidgets('a model that failed to open is not retried by itself', (
    tester,
  ) async {
    phone['ready'] = false;
    phone['installed'] = true;
    phone['error'] = 'broken';
    final l10n = await open(tester);
    await tester.pump(const Duration(seconds: 2));
    expect(calls, isEmpty);
    expect(find.text(l10n.vocalSeparationRetry), findsOneWidget);
  }, variant: android);

  testWidgets('a slider saves its value and Reset returns the defaults', (
    tester,
  ) async {
    final l10n = await open(tester);
    await tap(tester, find.text(l10n.vocalTuningTitle));

    AppSlider slider(String id) =>
        tester.widget(find.byKey(ValueKey('vocal-tuning-$id')));
    slider('max-load').onChanged!(35);
    await tester.pump();
    expect(calls, isEmpty);
    slider('max-load').onChangeEnd!(35);
    await tester.pump(const Duration(milliseconds: 300));
    expect(calls.single.method, 'setTuning');
    expect(
      VocalTuning.fromMap(calls.single.arguments as Map),
      const VocalTuning(maxLoad: 35),
    );

    await tap(tester, find.byKey(const ValueKey('vocal-tuning-hold')));
    expect(
      VocalTuning.fromMap(calls.last.arguments as Map),
      const VocalTuning(maxLoad: 35, hold: false),
    );

    await tap(tester, find.text(l10n.vocalTuningReset));
    expect(
      VocalTuning.fromMap(calls.last.arguments as Map),
      const VocalTuning(),
    );
  }, variant: android);

  testWidgets('a slow phone is told so and can be tested again', (
    tester,
  ) async {
    phone
      ..['model'] = 'light'
      ..['backend'] = 'cpu'
      ..['windowMs'] = 5900;
    final l10n = await open(tester);
    await tap(tester, find.text(l10n.vocalTuningTitle));
    expect(
      find.text(l10n.vocalTuningLoad(l10n.vocalTuningModelLight, 'CPU', 120)),
      findsOneWidget,
    );
    expect(find.text(l10n.vocalTuningTooSlow), findsOneWidget);

    playbackVocalSeparation.value = true;
    measuring = Completer();
    await tap(tester, find.text(l10n.vocalTuningMeasure));
    expect(calls.last.method, 'measure');
    await tester.pump(const Duration(milliseconds: 600));
    expect(find.text(l10n.vocalTuningAdjusting), findsOneWidget);
    expect(find.text(l10n.vocalTuningMeasured), findsNothing);

    measuring!.complete();
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 600));
    expect(find.text(l10n.vocalTuningAdjusting), findsNothing);
    expect(find.text(l10n.vocalTuningMeasured), findsOneWidget);
    // The fitted blend applies to the song playing.
    expect(playbackVocalSeparationRevision.value, 1);
  }, variant: android);

  for (final mornye in [false, true]) {
    testWidgets('the model and processor can be chosen, Mornye: $mornye', (
      tester,
    ) async {
      final l10n = await open(tester, mornye: mornye);
      await tap(tester, find.text(l10n.vocalTuningTitle));
      expect(find.text(l10n.vocalTuningMaxLoad), findsOneWidget);

      await tap(tester, find.text(l10n.vocalTuningModelSize(30)));
      expect(
        VocalTuning.fromMap(calls.last.arguments as Map),
        const VocalTuning(model: 'light'),
      );
      expect(find.text(l10n.vocalTuningCustom), findsOneWidget);
      // A chosen model is used whatever its load.
      expect(find.text(l10n.vocalTuningMaxLoad), findsNothing);

      await tap(tester, find.text('GPU'));
      expect(
        VocalTuning.fromMap(calls.last.arguments as Map),
        const VocalTuning(model: 'light', processor: 'gpu'),
      );
      expect(
        find.text(l10n.vocalTuningProcessorFellBack('GPU', 'NPU')),
        findsOneWidget,
      );
      phone['backend'] = 'webgpu-gpu';
      await tester.pump(const Duration(milliseconds: 600));
      await tester.pump();
      expect(find.text(l10n.vocalTuningProcessorHint), findsOneWidget);
      expect(tester.takeException(), isNull);
    }, variant: android);
  }

  testWidgets('a phone without an NPU is not offered one', (tester) async {
    phone
      ..['processors'] = ['auto', 'gpu', 'cpu']
      ..['backend'] = 'webgpu-gpu'
      ..['times'] = {'nnapi-npu': -1, 'webgpu-gpu': 1200, 'cpu': 4000};
    final l10n = await open(tester);
    await tap(tester, find.text(l10n.vocalTuningTitle));
    expect(find.text('NPU'), findsNothing);
    expect(find.textContaining('GPU 1.2 s, CPU 4.0 s, '), findsOneWidget);
    expect(
      find.textContaining(l10n.vocalTuningTimeFailed('NPU')),
      findsOneWidget,
    );
    expect(find.text('GPU'), findsWidgets);
  }, variant: android);

  for (final (longest, label) in [(null, '2 s'), (3000, '3 s')]) {
    testWidgets('the longest blend here is $label', (tester) async {
      if (longest != null) phone['maxOverlapMs'] = longest;
      final l10n = await open(tester);
      await tap(tester, find.text(l10n.vocalTuningTitle));
      final slider = tester.widget<AppSlider>(
        find.byKey(const ValueKey('vocal-tuning-overlap')),
      );
      slider.onChanged!(slider.max);
      await tester.pump();
      expect(find.text(label), findsOneWidget);
    }, variant: android);
  }

  testWidgets('only a changed overlap reloads a song being separated', (
    tester,
  ) async {
    const from = VocalTuning();
    await VocalSeparation.setTuning(from.copyWith(overlapMs: 500), from: from);
    expect(playbackVocalSeparationRevision.value, 0);
    playbackVocalSeparation.value = true;
    await VocalSeparation.setTuning(from.copyWith(cleanup: 80), from: from);
    expect(playbackVocalSeparationRevision.value, 0);
    await VocalSeparation.setTuning(from.copyWith(overlapMs: 500), from: from);
    expect(playbackVocalSeparationRevision.value, 1);
  }, variant: android);
}
