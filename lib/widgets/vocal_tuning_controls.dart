import 'dart:async';
import 'dart:math' show min;

import 'package:intl/intl.dart';
import 'package:material_ui/material_ui.dart';
import 'package:mornye/l10n/l10n.dart';
import 'package:mornye/services/vocal_separation.dart';
import 'package:mornye/widgets/app_icon.dart';
import 'package:mornye/widgets/app_slider.dart';
import 'package:mornye/widgets/settings_group.dart';
import 'package:mornye/widgets/slider_value_header.dart';

/// The processor in words; the model reports its runtime's id.
String vocalProcessorName(String? backend) => switch (backend) {
  'webgpu-gpu' || 'directml-gpu' => 'GPU',
  'nnapi-npu' || 'qnn-npu' || 'directml-npu' => 'NPU',
  _ => 'CPU',
};

/// How hard leftovers are removed, then the settings that fit separation to
/// the device, folded away. The app picks the model and processor on its own
/// until the user does.
class VocalTuningControls extends StatefulWidget {
  const VocalTuningControls({
    super.key,
    required this.state,
    required this.onState,
  });

  final VocalSeparationState state;

  final ValueChanged<VocalSeparationState> onState;

  @override
  State<VocalTuningControls> createState() => _VocalTuningControlsState();
}

class _VocalTuningControlsState extends State<VocalTuningControls> {
  bool _open = false;

  /// The values being dragged or saved, until the state reports them.
  VocalTuning? _draft;

  VocalTuning get _tuning => _draft ?? widget.state.tuning;

  Future<void> _save(VocalTuning tuning) async {
    setState(() => _draft = tuning);
    try {
      widget.onState(
        await VocalSeparation.setTuning(tuning, from: widget.state.tuning),
      );
    } on Exception {
      // The sheet keeps showing what the device uses.
    } finally {
      if (mounted && _draft == tuning) setState(() => _draft = null);
    }
  }

  /// The device was just tested, so the result is pointed out.
  bool _measured = false;

  Future<void> _measure() async {
    setState(() => _measured = false);
    try {
      final state = await VocalSeparation.measure(from: widget.state.tuning);
      if (!mounted) return;
      setState(() => _measured = true);
      widget.onState(state);
    } on Exception {
      // The open model stays in use.
    }
  }

  @override
  Widget build(BuildContext context) {
    final l10n = context.l10n;
    final theme = Theme.of(context);
    final note = theme.textTheme.bodySmall?.copyWith(
      color: theme.colorScheme.onSurfaceVariant,
    );
    final state = widget.state;
    final load = state.load;
    final tuning = _tuning;
    final processor = vocalProcessorName(state.backend);
    final automatic =
        tuning.model == VocalTuning.automatic &&
        tuning.processor == VocalTuning.automatic;
    final fellBack =
        !state.adjusting &&
        _draft == null &&
        tuning.processor != VocalTuning.automatic &&
        tuning.processor != processor.toLowerCase();
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _cleanup(l10n, note),
        Semantics(
          expanded: _open,
          child: ListTile(
            contentPadding: EdgeInsets.zero,
            leading: const AppIcon(Icons.tune_rounded),
            title: Text(l10n.vocalTuningTitle),
            subtitle: Text(
              automatic ? l10n.vocalTuningAutomatic : l10n.vocalTuningCustom,
            ),
            trailing: AppIcon(
              _open ? Icons.expand_less_rounded : Icons.expand_more_rounded,
            ),
            onTap: () => setState(() => _open = !_open),
          ),
        ),
        if (_open) ...[
          if (state.adjusting) ...[
            Text(
              state.downloading == null
                  ? l10n.vocalTuningAdjusting
                  : l10n.vocalSeparationDownloading(
                      (state.downloading! * 100).round(),
                    ),
              style: note,
            ),
            const SizedBox(height: 8),
            LinearProgressIndicator(value: state.downloading),
          ] else if (load != null) ...[
            Text(
              l10n.vocalTuningLoad(
                state.model == 'light'
                    ? l10n.vocalTuningModelLight
                    : l10n.vocalTuningModelQuality,
                processor,
                load,
              ),
              style: theme.textTheme.bodyMedium,
            ),
            if (load >= 100) ...[
              const SizedBox(height: 4),
              Text(
                l10n.vocalTuningTooSlow,
                style: note?.copyWith(color: theme.colorScheme.error),
              ),
            ],
          ],
          if (!state.adjusting && state.times.isNotEmpty) ...[
            const SizedBox(height: 4),
            Text(_times(l10n), style: note),
          ],
          if (_measured && !state.adjusting) ...[
            const SizedBox(height: 4),
            Text(l10n.vocalTuningMeasured, style: note),
          ],
          const SizedBox(height: 12),
          Wrap(
            spacing: 8,
            children: [
              FilledButton.tonal(
                onPressed: state.adjusting ? null : _measure,
                child: Text(l10n.vocalTuningMeasure),
              ),
              TextButton(
                onPressed: tuning == const VocalTuning()
                    ? null
                    : () => unawaited(_save(const VocalTuning())),
                child: Text(l10n.vocalTuningReset),
              ),
            ],
          ),
          const SizedBox(height: 16),
          _choice(
            id: 'model',
            title: l10n.vocalTuningModel,
            hint: l10n.vocalTuningModelHint,
            labels: {
              VocalTuning.automatic: l10n.vocalTuningAuto,
              'quality': l10n.vocalTuningModelSize(60),
              'light': l10n.vocalTuningModelSize(30),
            },
            selected: tuning.model,
            onChanged: (model) => _save(tuning.copyWith(model: model)),
            note: note,
          ),
          _choice(
            id: 'processor',
            title: l10n.vocalTuningProcessor,
            hint: fellBack
                ? l10n.vocalTuningProcessorFellBack(
                    tuning.processor.toUpperCase(),
                    processor,
                  )
                : l10n.vocalTuningProcessorHint,
            labels: {
              VocalTuning.automatic: l10n.vocalTuningAuto,
              for (final id in const ['npu', 'gpu', 'cpu'])
                if (state.processors.contains(id) || tuning.processor == id)
                  id: id.toUpperCase(),
            },
            selected: tuning.processor,
            onChanged: (id) => _save(tuning.copyWith(processor: id)),
            note: fellBack
                ? note?.copyWith(color: theme.colorScheme.error)
                : note,
          ),
          ..._sliders(l10n, note),
          SwitchListTile.adaptive(
            key: const ValueKey('vocal-tuning-hold'),
            contentPadding: EdgeInsets.zero,
            title: Text(l10n.vocalTuningHold),
            subtitle: Text(l10n.vocalTuningHoldHint, style: note),
            value: _tuning.hold,
            onChanged: (hold) => unawaited(_save(_tuning.copyWith(hold: hold))),
          ),
        ],
      ],
    );
  }

  /// How long each tested processor takes for one part, fastest first.
  String _times(AppLocalizations l10n) {
    final seconds = NumberFormat('0.0#', l10n.localeName);
    final fastest = <String, int>{};
    final failed = <String>{};
    for (final MapEntry(:key, :value) in widget.state.times.entries) {
      if (value < 0) {
        failed.add(vocalProcessorName(key));
        continue;
      }
      fastest.update(
        vocalProcessorName(key),
        (known) => min(known, value),
        ifAbsent: () => value,
      );
    }
    final sorted = fastest.entries.toList()
      ..sort((a, b) => a.value.compareTo(b.value));
    return l10n.vocalTuningTimes(
      seconds.format(widget.state.stepMs / 1000),
      [
        for (final entry in sorted)
          '${entry.key} ${seconds.format(entry.value / 1000)} s',
        for (final processor in failed)
          if (!fastest.containsKey(processor))
            l10n.vocalTuningTimeFailed(processor),
      ].join(', '),
    );
  }

  Widget _choice({
    required String id,
    required String title,
    required String hint,
    required Map<String, String> labels,
    required String selected,
    required Future<void> Function(String id) onChanged,
    required TextStyle? note,
  }) => Padding(
    key: ValueKey('vocal-tuning-$id'),
    padding: const EdgeInsets.only(bottom: 20),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Text(title, style: Theme.of(context).textTheme.bodyMedium),
        const SizedBox(height: 8),
        SettingsSegmentedChoice<String>(
          semanticLabel: title,
          options: [
            for (final MapEntry(:key, :value) in labels.entries)
              SettingsSegmentOption(value: key, label: value),
          ],
          selected: selected,
          // One change at a time: the next one waits for the model to open.
          enabled: !widget.state.adjusting,
          onChanged: (id) {
            if (id != selected) unawaited(onChanged(id));
          },
        ),
        const SizedBox(height: 8),
        Text(hint, style: note),
      ],
    ),
  );

  Widget _cleanup(AppLocalizations l10n, TextStyle? note) => _slider(
    note: note,
    id: 'cleanup',
    title: l10n.vocalTuningCleanup,
    hint: widget.state.mix == 0
        ? l10n.vocalTuningOriginalHint
        : l10n.vocalTuningCleanupHint,
    value: _tuning.cleanup,
    min: 0,
    max: 100,
    step: 10,
    format: (value) =>
        NumberFormat.percentPattern(l10n.localeName).format(value / 100),
    apply: (value) => _tuning.copyWith(cleanup: value),
  );

  Widget _slider({
    required TextStyle? note,
    required String id,
    required String title,
    required String hint,
    required int value,
    required int min,
    required int max,
    required int step,
    required String Function(int value) format,
    required VocalTuning Function(int value) apply,
  }) {
    final shown = value.clamp(min, max);
    return Padding(
      padding: const EdgeInsets.only(bottom: 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SliderValueHeader(title: title, value: format(shown)),
          AppSlider(
            key: ValueKey('vocal-tuning-$id'),
            value: shown.toDouble(),
            min: min.toDouble(),
            max: max.toDouble(),
            divisions: (max - min) ~/ step,
            label: format(shown),
            semanticLabel: title,
            semanticFormatterCallback: (value) => format(value.round()),
            onChanged: (value) => setState(() => _draft = apply(value.round())),
            onChangeEnd: (value) => unawaited(_save(apply(value.round()))),
          ),
          Text(hint, style: note),
        ],
      ),
    );
  }

  List<Widget> _sliders(AppLocalizations l10n, TextStyle? note) {
    final percent = NumberFormat.percentPattern(l10n.localeName);
    final seconds = NumberFormat('0.##', l10n.localeName);
    final tuning = _tuning;
    return [
      if (tuning.model == VocalTuning.automatic)
        _slider(
          note: note,
          id: 'max-load',
          title: l10n.vocalTuningMaxLoad,
          hint: l10n.vocalTuningMaxLoadHint,
          value: tuning.maxLoad,
          min: 20,
          max: 95,
          step: 5,
          format: (value) => percent.format(value / 100),
          apply: (value) => tuning.copyWith(maxLoad: value),
        ),
      _slider(
        note: note,
        id: 'ahead',
        title: l10n.vocalTuningAhead,
        hint: l10n.vocalTuningAheadHint,
        value: tuning.ahead,
        min: 1,
        max: 6,
        step: 1,
        format: (value) => '${(value * widget.state.stepMs / 1000).round()} s',
        apply: (value) => tuning.copyWith(ahead: value),
      ),
      _slider(
        note: note,
        id: 'overlap',
        title: l10n.vocalTuningOverlap,
        hint: l10n.vocalTuningOverlapHint,
        value: tuning.overlapMs,
        min: 250,
        max: widget.state.maxOverlapMs,
        step: 250,
        format: (value) => '${seconds.format(value / 1000)} s',
        apply: (value) => tuning.copyWith(overlapMs: value),
      ),
      if (widget.state.cores > 1 &&
          vocalProcessorName(widget.state.backend) == 'CPU')
        _slider(
          note: note,
          id: 'cores',
          title: l10n.vocalTuningCores,
          hint: l10n.vocalTuningCoresHint,
          value: tuning.cpuThreads,
          min: 0,
          max: widget.state.cores,
          step: 1,
          format: (value) =>
              value == 0 ? l10n.vocalTuningCoresAuto : value.toString(),
          apply: (value) => tuning.copyWith(cpuThreads: value),
        ),
    ];
  }
}
