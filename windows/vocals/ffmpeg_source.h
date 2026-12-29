#pragma once

#include <windows.h>

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "stream.h"

namespace vocals {

enum class SourceStatus { kOpening, kReady, kUnsupported, kFailed };

// A song decoded by ffmpeg.exe into a temporary file, which Windows deletes
// with its last handle.
class FfmpegSource : public PcmSource {
 public:
  FfmpegSource(const std::wstring& ffmpeg, const std::wstring& input,
               const std::wstring& headers);
  ~FfmpegSource() override;

  SourceStatus status() const { return status_; }
  // Frames of the song, a little more than there are while it still decodes.
  int64_t DeclaredFrames() const;

  int rate() const override { return rate_; }
  int64_t Available() const override { return available_; }
  bool Ended() const override { return ended_; }
  bool Read(int64_t frame, int count, float* stereo) override;

 private:
  void Decode();
  void ReadMessages();
  bool ParseHeader(std::vector<uint8_t>& data);
  bool Append(const uint8_t* data, size_t size);
  bool RoomFor(double seconds) const;

  HANDLE process_ = nullptr;
  HANDLE output_ = nullptr;
  HANDLE messages_ = nullptr;
  HANDLE file_ = INVALID_HANDLE_VALUE;
  std::wstring temporary_;
  std::thread decoder_, listener_;
  std::atomic<SourceStatus> status_{SourceStatus::kOpening};
  std::atomic<int64_t> available_{0};
  std::atomic<bool> ended_{false};
  std::atomic<bool> stopping_{false};
  // Negative until ffmpeg has said it.
  std::atomic<double> seconds_{-1};
  std::atomic<bool> silent_{false};
  int rate_ = 0;
  int channels_ = 0;
  std::vector<uint8_t> rest_;
  std::vector<float> mono_;
};

std::wstring QuoteArgument(const std::wstring& argument);

}  // namespace vocals
