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
  <a href="#what-is-different">What is different</a> ·
  <a href="#song-mixer">Song mixer</a> ·
  <a href="#install">Install</a> ·
  <a href="#development">Development</a> ·
  <a href="#update-from-the-official-mornye">Updates</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

Mornye Vocal is an unofficial, modified version of [Mornye](https://github.com/mornyeapp/Mornye), the open-source music player by zarzet and its contributors. It has everything from the official app and adds one thing for Android and Windows: **its mixer for vocals, drums, bass and the rest also runs on the GPU or NPU**, so songs are taken apart faster.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/showcase-dark.png">
  <img src="assets/readme/showcase-light.png" width="100%" alt="Mornye screens: Library, Now Playing, Lyrics and Equalizer">
</picture>

## What is different

Compared with the official Mornye 5.6.7:

| | Official Mornye | Mornye Vocal | What you notice |
|---|---|---|---|
| Song mixer runs on | CPU | NPU, GPU or CPU | The CPU stays free. On a Windows laptop with an Intel Arc 140V songs are taken apart 4 times as fast |
| Choice of the processor | None | Auto, NPU, GPU or CPU, in the settings | You decide between speed, heat and battery |
| Slow devices | The mixer is refused when the device takes songs apart at less than 1.7 times the speed they play | Never refused for its speed | It can be tried on any phone, tablet or PC with about 6 GB of memory |
| Check before use | Not needed | Every NPU and GPU is compared with the CPU first | A processor that sounds wrong is never used |
| Backup with a download history | On Android, restoring stops with an error | Can be restored | Moving to another phone works |
| Downloads | Android, iOS, Windows, macOS and Linux | 64-bit Android and 64-bit Windows only | On another device, use the official app |
| App id and data | Its own | Its own | Both apps can be installed side by side |
| Updates | Inside the app | From [Releases](https://github.com/HuSand/mornye-vocal/releases) | You install new versions yourself |

Everything else, such as the look, the lyrics and the players, is the official app.

## Song mixer

The mixer, its model and its look are the official ones. Open *Vocals and instruments* from the lyrics menu and set the vocals, the drums, the bass and the other instruments on their own.

What this version adds is the speed. The official app works the parts out on the processor only. Here the app also tries the other processors of the device, checks each against the processor, and uses one only when it is faster and sounds the same.

| Runs on | Devices | Time for 7.8 s of song |
|---|---|---|
| NPU, QNN | Android phones with a Snapdragon whose NPU takes the model | 1.3 s on a Snapdragon 8 Elite, in its most frugal mode |
| GPU, WebGPU | Other Android phones | 1.2 to 1.6 s on a Snapdragon 8 Elite |
| GPU, DirectML | Windows computers | 0.4 s on an Intel Arc 140V |
| NPU, DirectML | Windows computers whose NPU takes the model | Not seen yet: the Intel Core Ultra 7 258V's does not |
| CPU | All, when nothing else is faster | 1.5 s on the same computer |

- **Offline.** The model (84 MB) is downloaded once. After that, songs are taken apart on the device and never sent anywhere.
- **Nothing you have to set.** The app picks the processor itself and remembers it. An NPU first prepares the model for itself, which takes about 20 seconds, once.
- **Your choice, if you want one.** In the settings of the mixer, *Processor* offers Auto, NPU, GPU and CPU. It also works while a song plays. When the device cannot use your choice, the CPU does the work.
- **No speed limit.** The official app refuses devices that are not fast enough. This one lets you try. On a device slower than the song itself, the song plays whole. It still needs about 6 GB of memory, or the system closes the app.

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
> The update notice inside the app comes from the official Mornye, and its download is the official app without these changes. Get updates for this build from [Releases](https://github.com/HuSand/mornye-vocal/releases/latest).

## Development

The code is the official one, so its structure stays the same. These parts are ours:

| Path | Contents |
|---|---|
| [`rust_backend/crates/stems/src/onnx.rs`](rust_backend/crates/stems/src/onnx.rs) | Writes the official model as a graph for other processors |
| [`rust_backend/crates/stems/src/onnx/neural.rs`](rust_backend/crates/stems/src/onnx/neural.rs) | The same model in five stages that an NPU can run |
| [`rust_backend/crates/mobile/src/parts_runner.rs`](rust_backend/crates/mobile/src/parts_runner.rs) | Tries the processors and picks one |
| [`SongPartsProcessors.kt`](android/app/src/main/kotlin/com/zarz/mornye/SongPartsProcessors.kt) | The NPU and the GPU on Android, through ONNX Runtime |
| [`windows/parts/`](windows/parts) | The GPU and the NPU on Windows, through Windows ML |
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
| [Windows](.github/workflows/windows.yml) | Push to `main` that changes the app | Tests the Windows part of the mixer and builds the Windows app, kept for 7 days. Also runs for a release commit |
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
- Scopes: `stems`, `player`, `android`, `tools`, `release`, or another part of the app
- Imperative mood, lower case, no full stop, at most 72 characters: `fix(stems): keep the song going when the GPU runs out of memory`
- One change per commit. Updates are merge commits named `Merge upstream v5.6.1`

## License

[LGPL-3.0](LICENSE), like the official Mornye. Copyright and third-party notices are in [NOTICE](NOTICE). The model is [HTDemucs](https://huggingface.co/adefossez/HTDemucs) (MIT), downloaded by the app and not included.

This version has been modified since December 2026, and every change is in the commit history. It is not affiliated with or endorsed by the official Mornye, so please report problems [here](https://github.com/HuSand/mornye-vocal/issues) and not there.

