<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo/svg/mornye-lockup-horizontal-dark.svg">
    <img src="assets/brand/logo/svg/mornye-lockup-horizontal-light.svg" width="400" alt="Mornye">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/HuSand/mornye-vocal/actions/workflows/ci.yml"><img src="https://github.com/HuSand/mornye-vocal/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/HuSand/mornye-vocal/actions/workflows/release.yml"><img src="https://github.com/HuSand/mornye-vocal/actions/workflows/release.yml/badge.svg" alt="Release status"></a>
</p>

<p align="center">
  <a href="#vocal-separation">Vocal separation</a> ·
  <a href="#install">Install</a> ·
  <a href="#development">Development</a> ·
  <a href="#update-from-the-official-mornye">Updates</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

Mornye Vocal is an unofficial, modified version of [Mornye](https://github.com/mornyeapp/Mornye), the open-source music player by zarzet and its contributors. It has everything from the official app and adds one thing for Android and Windows: **turn the vocals of any song down or up while it plays**, worked out on the device itself.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/showcase-dark.png">
  <img src="assets/readme/showcase-light.png" width="100%" alt="Mornye screens: Library, Now Playing, Lyrics and Equalizer">
</picture>

## Vocal separation

<table>
  <tr>
    <td align="center" width="50%" valign="top"><img src="docs/vocal-mix.webp" width="280" alt="Vocal separation sheet with Karaoke chosen and the vocals reduced by 100%"></td>
    <td align="center" width="50%" valign="top"><img src="docs/vocal-tuning.webp" width="280" alt="Settings for the model, the processor and the speed"></td>
  </tr>
  <tr>
    <td align="center" valign="top"><b>Mix.</b> Karaoke, only the vocals, or anything between. Open it from the player or the lyrics.</td>
    <td align="center" valign="top"><b>Fit to this device.</b> The app tests the phone or computer and picks the model and processor. You can choose them yourself.</td>
  </tr>
</table>

- **Offline.** The model is downloaded once. After that, songs are separated on the device and never sent anywhere.
- **Two models.** The 60 MB one sounds better, the 30 MB one is for slower devices.
- **A few seconds ahead.** The song keeps playing while the next part is prepared, so a change is heard shortly after you make it.
- **Beside the official mixer.** *Vocals and instruments* from the official app sets four parts on the processor. Only one of the two changes a song at a time, the one you used last.

| Processor | Devices | Time for about 5 s of song, 60 MB model |
|---|---|---|
| NPU, Qualcomm Hexagon | Snapdragon 888 and newer | 0.2 s on a Snapdragon 8 Elite |
| NPU, Samsung ENN | Exynos, tested on the 2400 | 0.8 s on a Galaxy S24 |
| GPU, WebGPU | Most other phones | 2 to 3.5 s on the same phones |
| GPU, DirectML | Windows computers | 0.5 s on an Intel Arc 140V |
| CPU | All, as the last resort | 5 to 8.5 s on the same phones, slower than the song plays. 2.9 s on a laptop |

Mono and stereo songs can be separated. Dolby and multichannel songs play unchanged. On Android so does bit-perfect output. On Windows the changed sound is no longer bit-perfect; turn the vocals back to normal and the original file plays again.

## Install

### Android

Needs Android 7 or newer on a 64-bit ARM phone.

1. Download the APK from [Releases](https://github.com/HuSand/mornye-vocal/releases/latest).
2. Open it and allow the install when Android asks.

It has its own id, `com.zarz.mornye.vocal`, so it installs next to the official Mornye and leaves that app and its data alone. A newer version installs over the old one and keeps the data.

### Windows

Needs a 64-bit Intel or AMD computer.

1. Download the file ending in `windows-x64.zip` from [Releases](https://github.com/HuSand/mornye-vocal/releases/latest).
2. Unpack it and start `mornye.exe` in it. There is no installer.

The app is not signed, so Windows may warn about an unknown publisher. It keeps its data apart from the official Mornye and from its own folder, so you can replace that folder with a newer version.

> [!NOTE]
> The update notice inside the app comes from the official Mornye, and its download is the official app without vocal separation. Get updates for this build from [Releases](https://github.com/HuSand/mornye-vocal/releases/latest).

## Development

The code is the official one, so its structure stays the same. These parts are ours:

| Path | Contents |
|---|---|
| [`android/app/src/main/kotlin/com/zarz/mornye/`](android/app/src/main/kotlin/com/zarz/mornye) `Vocal*.kt` | Models, processors and the audio processing |
| [`lib/services/vocal_separation.dart`](lib/services/vocal_separation.dart) | The link between the app and the separation |
| [`windows/vocals/`](windows/vocals), [`lib/services/desktop_vocals.dart`](lib/services/desktop_vocals.dart) | The separation on Windows: a small library that feeds the player |
| [`lib/widgets/`](lib/widgets) `vocal_*.dart` | The sheet and its settings |
| [`tools/`](tools) `*.py`, `*.sh`, `*.ps1` | Releases, signing and updates from the official Mornye |
| [`.github/`](.github) | CI and releases |

### Run the tests

You need the Flutter version in [`.fvmrc`](.fvmrc), Java 25, the Android SDK and Rust.

```sh
dart scripts/prepare_flutter_sdk.dart && flutter pub get && dart scripts/gen_l10n.dart
flutter analyze && flutter test
(cd android && ./gradlew :app:testDebugUnitTest)
bash scripts/check_rust_backend.sh
```

### Build the APK

```sh
MORNYE_RUST_ANDROID_ABIS=arm64-v8a bash scripts/build_android.sh --lite
```

The APK lands in `build/app/outputs/flutter-apk/app-arm64-v8a-release.apk`. Without the signing key it gets a debug signature of your own computer, and Android refuses to install it over an app from Releases.

## CI and releases

| Workflow | Starts on | Does |
|---|---|---|
| [CI](.github/workflows/ci.yml) | Push to `main`, pull request | Finds what changed, then analyzes, tests and builds only those parts |
| [Windows](.github/workflows/windows.yml) | Push to `main` that changes the app | Tests the vocal separation and builds the Windows app, kept for 7 days. Also runs for a release commit |
| [Release](.github/workflows/release.yml) | Version tag such as `v5.6.1-vocal.1` | Signs the APK that CI built from that commit and publishes it with the Windows app under [Releases](https://github.com/HuSand/mornye-vocal/releases) |

A version is the official version we are based on, plus our own number: `5.6.1-vocal.2` is our second release on Mornye 5.6.1. `pubspec.yaml` keeps the official version. To release:

1. Describe the version in `CHANGELOG.md` under `## 5.6.1-vocal.2 - YYYY-MM-DD`. This becomes the release text.
2. Commit as `chore(release): 5.6.1-vocal.2`, push to `main` and wait until CI and Windows are green.
3. Tag that commit: `git tag v5.6.1-vocal.2 && git push origin v5.6.1-vocal.2`.

Release stops with an error when the tag and the version differ, CI is not green for that commit, or the signing key is missing. The key is stored once with `tools/set_signing_secrets.ps1`.

## Update from the official Mornye

```sh
git remote add upstream https://github.com/mornyeapp/Mornye.git   # once
bash tools/update_upstream.sh                                      # or a release, such as v5.6.1
```

The script tags the state before, merges, joins the texts, keeps our README, changelog and workflows, and commits only when `flutter analyze` is clean. If other files conflict, it names them and stops. Nothing is pushed.

## Commit messages

Write them in English and follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```
<type>(<scope>): <what the commit does>

<why, when it is not obvious>
```

- Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `ci`, `chore`
- Scopes: `vocal`, `player`, `android`, `tools`, `release`, or another part of the app
- Imperative mood, lower case, no full stop, at most 72 characters: `fix(vocal): keep the song going when the GPU runs out of memory`
- One change per commit. Updates are merge commits named `Merge upstream v5.6.1`

## License

[LGPL-3.0](LICENSE), like the official Mornye. Copyright and third-party notices are in [NOTICE](NOTICE).

This version has been modified since December 2026, and every change is in the commit history. It is not affiliated with or endorsed by the official Mornye, so please report problems [here](https://github.com/HuSand/mornye-vocal/issues) and not there.

The APK also contains the Qualcomm AI Engine Direct runtime, which is not open source and comes under [Qualcomm's own license](https://softwarecenter.qualcomm.com/api/download/software/licenses/ai_model_hub/v1/LICENSE.pdf). The separation models come from [Ultimate Vocal Remover](https://github.com/TRvlvr/model_repo) and are downloaded by the app, not included.
