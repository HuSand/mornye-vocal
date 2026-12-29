#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

// Plays a song with its vocals mixed down or up, window by window. It mirrors
// VocalStream.kt of the Android app, but reads the song at any place instead
// of being fed, because the desktop decodes the whole song beforehand.
namespace vocals {

// Decoded interleaved stereo that may still be growing.
class PcmSource {
 public:
  virtual ~PcmSource() = default;
  virtual int rate() const = 0;
  // Frames that can be read now.
  virtual int64_t Available() const = 0;
  // Whether Available is the whole song.
  virtual bool Ended() const = 0;
  // Reads frames that are available.
  virtual bool Read(int64_t frame, int count, float* stereo) = 0;
};

// What the user may change while a song plays.
struct Controls {
  std::atomic<int> mix{0};
  std::atomic<int> ahead{1};
  std::atomic<bool> hold{true};
  // Raised to separate again what has not played yet.
  std::atomic<uint64_t> revision{0};
  std::atomic<bool> failed{false};
};

struct Job {
  uint64_t generation = 0;
  int64_t window = 0;
  uint64_t revision = 0;
  // The song at its own rate, silent past its end.
  std::vector<float> input;
};

class WindowStream {
 public:
  using Clock = std::chrono::steady_clock;

  WindowStream(std::shared_ptr<PcmSource> source, Controls& controls,
               int overlap_ms, std::function<void()> on_work,
               std::function<void()> on_late);

  // Mixed frames from the current position. Blocks until they are ready.
  // Returns 0 at the end of the song and -1 after Cancel.
  int Read(float* out, int frames);
  void Seek(int64_t frame);
  // Ends a blocked Read, and every later one.
  void Cancel();
  // Lets reads return the song unchanged until the next Seek, or for a second.
  // A player that waits for a read cannot seek.
  void Interrupt();

  // How soon this stream needs a window: 0 now, -1 never.
  int Urgency();
  bool Take(Job& job);
  // vocals has the length of the job's input.
  void Finish(const Job& job, std::vector<float> vocals);
  void Abandon(const Job& job);

  int window_frames() const { return window_frames_; }
  int rate() const { return rate_; }
  // Whether separated audio was in the last read.
  bool active() const { return active_; }
  int late_windows() const { return late_windows_; }
  int64_t position() const { return position_; }

 private:
  struct Window {
    std::vector<float> vocals;
    uint64_t revision = 0;
    bool done = false;
    bool running = false;
  };

  int64_t Index(int64_t frame) const { return (frame - origin_) / step_; }
  int64_t Start(int64_t index) const { return origin_ + index * step_; }
  Window* At(int64_t index);
  Window& Ensure(int64_t index);
  bool Needed(int64_t index) const;
  bool Loaded(int64_t index) const;
  void DropPlayed();
  // The window to separate next, or -1.
  int64_t Next();
  bool MustWait(Clock::time_point now);
  int Produce(float* out, int frames);

  const std::shared_ptr<PcmSource> source_;
  Controls& controls_;
  const std::function<void()> on_work_;
  const std::function<void()> on_late_;
  const int rate_;
  const int window_frames_;
  const int overlap_;
  const int step_;

  std::mutex mutex_;
  std::condition_variable changed_;
  uint64_t generation_ = 0;
  int64_t origin_ = 0;
  std::atomic<int64_t> position_{0};
  // windows_[0] is window first_.
  std::deque<Window> windows_;
  int64_t first_ = 0;
  bool started_ = false;
  bool waiting_ = true;
  int64_t given_up_ = -1;
  Clock::time_point waiting_since_;
  Clock::time_point progress_at_;
  int64_t loaded_before_ = 0;
  Clock::time_point interrupted_until_{};
  bool cancelled_ = false;
  float level_ = 0;
  std::atomic<bool> active_{false};
  std::atomic<int> late_windows_{0};
};

}  // namespace vocals
