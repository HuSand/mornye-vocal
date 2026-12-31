# Changelog

What this build adds to the official Mornye. Each version here becomes the text of its [GitHub release](https://github.com/HuSand/mornye-vocal/releases). The changes of the official app are in [its own changelog](https://github.com/mornyeapp/Mornye/blob/main/CHANGELOG.md).

## 5.6.1-vocal.2 - 2026-12-31

### Added

- **Vocal separation on Windows.** The same two models, mix and settings as on the phone, worked out on the computer's graphics card or processor. Tested on Windows 11 with Intel graphics; NVIDIA, AMD and exclusive output are not tested yet. While the vocals are changed, the sound is not bit-perfect.
- **A cleaner voice on computers.** The separated parts can blend into each other for up to 3 seconds instead of 2, so there is less change in sound where they meet.
- **Vocals button in the desktop player**, beside the song title.
- **A Windows download.** Releases now hold the Windows app beside the APK. It has its own name and data, so it runs next to the official Mornye.

### Fixed

- Searching the settings finds vocal separation.

## 5.6.1-vocal.1 - 2026-12-28

### Added

- **Vocal separation.** Turn the vocals down for karaoke, keep only the vocals, or pick anything between while the song plays. The button is in the player and in the lyrics.
- **Works offline.** The model is downloaded once, and the songs never leave the phone.
- **Runs on the NPU.** Snapdragon 888 and newer and the Exynos 2400 separate far faster than the song plays. Other phones use the GPU or the CPU.
- **Fits itself to the phone.** The app tests each processor and picks between the 60 MB model, which sounds better, and the faster 30 MB one. Model, processor, load limit and more can also be set by hand.
- **Remove leftovers.** A slider cleans up what is still faintly heard of the removed part.
- **Lives next to the official app.** It has its own id, so both can be installed and keep their own data.
