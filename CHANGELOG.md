# Changelog

What this build adds to the official Mornye. Each version here becomes the text of its [GitHub release](https://github.com/HuSand/mornye-vocal/releases). The changes of the official app are in [its own changelog](https://github.com/mornyeapp/Mornye/blob/main/CHANGELOG.md).

## 5.6.7-vocal.1 - 2027-01-02

### Added

- **Everything from the official Mornye 5.6.7**, such as the mixer for vocals, drums, bass and the rest, lyrics word by word, and players and lock screens you put together yourself. [Full list](https://github.com/mornyeapp/Mornye/blob/v5.6.7/CHANGELOG.md).
- **The official mixer runs on the NPU and the GPU.** The official app takes songs apart on the processor only. This version also tries the NPU of a Snapdragon phone, the GPU of any Android phone, and the NPU and the GPU on Windows, and uses one only when it is faster and sounds the same. Without one, it works as in the official app.
- **Choose the processor.** The settings of the mixer have a new choice: Auto, NPU, GPU or CPU. It also works while a song plays. When the device cannot use your choice, the CPU does the work.
- **No speed limit.** The official app refuses the mixer on devices that are not fast enough. This version lets every device with about 6 GB of memory try. On a device slower than the song itself, the song plays whole.

### Changed

- The official mixer, *Vocals and instruments*, replaces our own vocal separation with its button, sheet and settings. It has a slider each for vocals, drums, bass and the rest, and needs a new model of 84 MB. The old models are deleted from the device.
- Tested on the NPU of the Snapdragon 8 Elite. The Exynos NPU does not support the new model, so those phones use the GPU.

### Fixed

- Backups that hold a download history can be restored again. In the official 5.6.7 this stops with an error.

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
