import 'dart:async';

import 'package:material_ui/material_ui.dart';
import 'package:mornye/l10n/l10n.dart';
import 'package:mornye/services/playback_deck.dart';
import 'package:mornye/services/vocal_separation.dart';
import 'package:mornye/theme/app_tokens.dart';
import 'package:mornye/widgets/app_bottom_sheet.dart';
import 'package:mornye/widgets/app_icon.dart';
import 'package:mornye/widgets/app_icon_button.dart';
import 'package:mornye/widgets/settings_group.dart';
import 'package:mornye/widgets/vocal_tuning_controls.dart';

/// Opens the vocal separation sheet from the lyrics, across from the lyrics
/// options and styled like them; Android and Windows.
///
/// [onSheetChanged] tells the player when the sheet opens and closes, so it
/// keeps its controls visible meanwhile.
class VocalSeparationButton extends StatefulWidget {
  const VocalSeparationButton({
    super.key,
    required this.colorScheme,
    this.onSheetChanged,
  });

  final ColorScheme colorScheme;
  final ValueChanged<bool>? onSheetChanged;

  @override
  State<VocalSeparationButton> createState() => _VocalSeparationButtonState();
}

class _VocalSeparationButtonState extends State<VocalSeparationButton> {
  bool _separating = false;

  @override
  void initState() {
    super.initState();
    if (VocalSeparation.available) unawaited(_refresh());
  }

  Future<void> _refresh() async {
    try {
      final state = await VocalSeparation.state();
      if (mounted) setState(() => _separating = state.ready && state.mix != 0);
    } on Exception {
      // The channel is missing in tests and in a background engine.
    }
  }

  Future<void> _open() async {
    widget.onSheetChanged?.call(true);
    try {
      await showVocalSeparationSheet(context);
    } finally {
      widget.onSheetChanged?.call(false);
      await _refresh();
    }
  }

  @override
  Widget build(BuildContext context) {
    if (!VocalSeparation.available) return const SizedBox.shrink();
    final colorScheme = widget.colorScheme;
    // Filled while separating, as the lyrics options are while open.
    final foreground = _separating
        ? colorScheme.surface
        : colorScheme.onSurface;
    return AppIconButton.filledTonal(
      key: const ValueKey('lyrics-vocal-separation'),
      tooltip: context.l10n.vocalSeparationTooltip,
      icon: AppIcon(_separating ? Icons.mic_rounded : Icons.mic_none_rounded),
      style: IconButton.styleFrom(
        foregroundColor: foreground,
        backgroundColor: colorScheme.onSurface.withValues(
          alpha: _separating ? 0.85 : 0.16,
        ),
      ),
      onPressed: _open,
    );
  }
}

/// Opens the model setup and mix slider, from Now Playing or Settings.
Future<void> showVocalSeparationSheet(BuildContext context) =>
    showAppBottomSheet<void>(
      context: context,
      title: context.l10n.vocalSeparationTitle,
      maxHeightFactor: 0.85,
      builder: (_) => const VocalSeparationSheet(),
    );

/// The mix slider, or the model's setup while it is not ready.
class VocalSeparationSheet extends StatefulWidget {
  const VocalSeparationSheet({super.key});

  @override
  State<VocalSeparationSheet> createState() => _VocalSeparationSheetState();
}

class _VocalSeparationSheetState extends State<VocalSeparationSheet> {
  VocalSeparationState? _state;
  Timer? _poll;
  double? _dragging;

  /// The app forgets the open model when it closes, so a model that is already
  /// on the device is opened again once, without asking.
  bool _reopened = false;

  @override
  void initState() {
    super.initState();
    unawaited(_load());
    // Download progress, the song's format and the backend change on their own.
    _poll = Timer.periodic(
      const Duration(milliseconds: 500),
      (_) => unawaited(_load()),
    );
  }

  @override
  void dispose() {
    _poll?.cancel();
    super.dispose();
  }

  Future<void> _load() async {
    try {
      final state = await VocalSeparation.state();
      if (!mounted) return;
      if (state.installed &&
          !state.ready &&
          !state.preparing &&
          state.error == null &&
          !_reopened) {
        _reopened = true;
        await _prepare();
        return;
      }
      setState(() => _state = state);
    } on Exception {
      // Keeps the last state.
    }
  }

  Future<void> _prepare() async {
    setState(() => _state = _withPreparing(_state));
    try {
      final state = await VocalSeparation.prepare();
      if (mounted) setState(() => _state = state);
    } on Exception {
      await _load();
    }
  }

  static VocalSeparationState _withPreparing(VocalSeparationState? state) =>
      VocalSeparationState(
        preparing: true,
        mix: state?.mix ?? 0,
        tuning: state?.tuning ?? const VocalTuning(),
      );

  /// Shown from the moment the user picks a mix until the state reports it.
  int? _pendingMix;

  Future<void> _setMix(int mix) async {
    setState(() => _pendingMix = mix);
    try {
      await VocalSeparation.setMix(mix);
      await _load();
    } finally {
      if (mounted) setState(() => _pendingMix = null);
    }
  }

  @override
  Widget build(BuildContext context) {
    final l10n = context.l10n;
    final theme = Theme.of(context);
    final state = _state;
    final Widget body;
    if (state == null) {
      body = const Padding(
        padding: EdgeInsets.all(24),
        child: Center(child: CircularProgressIndicator()),
      );
    } else if (state.preparing) {
      final downloading = state.downloading;
      body = Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            downloading != null
                ? l10n.vocalSeparationDownloading((downloading * 100).round())
                : l10n.vocalSeparationPreparing,
          ),
          const SizedBox(height: 16),
          LinearProgressIndicator(value: downloading),
        ],
      );
    } else if (!state.ready) {
      final failed = state.error != null;
      body = Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(failed ? l10n.vocalSeparationFailed : l10n.vocalSeparationSetup),
          const SizedBox(height: 16),
          FilledButton(
            onPressed: _prepare,
            child: Text(
              failed ? l10n.vocalSeparationRetry : l10n.vocalSeparationPrepare,
            ),
          ),
        ],
      );
    } else {
      final mix = _dragging?.round() ?? _pendingMix ?? state.mix;
      final label = switch (mix) {
        0 => l10n.vocalSeparationOriginal,
        < 0 => l10n.vocalSeparationLessVocals(-mix),
        _ => l10n.vocalSeparationLessBacking(mix),
      };
      final unsupported =
          state.formatSupported == false ||
          playbackVocalSeparationBypassed.value;
      final status = switch (mix) {
        0 => null,
        _ when unsupported => l10n.vocalSeparationUnsupported,
        _ when state.active => l10n.vocalSeparationActive(
          vocalProcessorName(state.backend),
        ),
        _ => l10n.vocalSeparationStarting,
      };
      body = Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          SettingsSegmentedChoice<int>(
            options: [
              SettingsSegmentOption(
                value: -100,
                label: l10n.vocalSeparationKaraoke,
              ),
              SettingsSegmentOption(value: 0, label: l10n.vocalSeparationReset),
              SettingsSegmentOption(
                value: 100,
                label: l10n.vocalSeparationVocalsOnly,
              ),
            ],
            selected: mix,
            onChanged: (mix) => unawaited(_setMix(mix)),
          ),
          const SizedBox(height: 20),
          Text(
            label,
            style: theme.textTheme.titleMedium,
            textAlign: TextAlign.center,
          ),
          Slider(
            value: mix.toDouble(),
            min: -100,
            max: 100,
            divisions: 40,
            label: label,
            onChanged: (value) => setState(() => _dragging = value),
            onChangeEnd: (value) {
              setState(() => _dragging = null);
              unawaited(_setMix(value.round()));
            },
          ),
          if (status != null) ...[
            const SizedBox(height: 4),
            Row(
              children: [
                Icon(
                  unsupported
                      ? Icons.info_outline_rounded
                      : state.active
                      ? Icons.graphic_eq_rounded
                      : Icons.hourglass_top_rounded,
                  size: 18,
                  color: unsupported
                      ? theme.colorScheme.onSurfaceVariant
                      : theme.colorScheme.primary,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(status, style: theme.textTheme.bodyMedium),
                ),
              ],
            ),
            if (!unsupported && !state.active) ...[
              const SizedBox(height: 8),
              const LinearProgressIndicator(),
            ],
          ],
          const SizedBox(height: 12),
          Text(
            l10n.vocalSeparationDelay,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: 12),
          VocalTuningControls(
            state: state,
            onState: (state) {
              if (mounted) setState(() => _state = state);
            },
          ),
        ],
      );
    }
    final tokens = context.tokens;
    return SingleChildScrollView(
      padding: EdgeInsets.fromLTRB(
        tokens.gapXl,
        tokens.gapSm,
        tokens.gapXl,
        tokens.gapXl,
      ),
      child: body,
    );
  }
}
