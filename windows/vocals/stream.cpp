#include "stream.h"

#include <algorithm>
#include <cmath>

#include "dsp.h"

namespace vocals {
namespace {

using namespace std::chrono_literals;

// A model that stops working is not waited for.
constexpr auto kMaxStall = 20s;
constexpr auto kMaxWait = 45s;
constexpr double kRampSeconds = 0.05;

}  // namespace

WindowStream::WindowStream(std::shared_ptr<PcmSource> source, Controls& controls,
                           int overlap_ms, std::function<void()> on_work,
                           std::function<void()> on_late)
    : source_(std::move(source)),
      controls_(controls),
      on_work_(std::move(on_work)),
      on_late_(std::move(on_late)),
      rate_(source_->rate()),
      window_frames_(static_cast<int>(
          (int64_t(kFrames) * rate_ + kModelRate - 1) / kModelRate)),
      overlap_(static_cast<int>(std::min<int64_t>(
          int64_t(rate_) * overlap_ms / 1000, window_frames_ / 2))),
      step_(window_frames_ - overlap_),
      waiting_since_(Clock::now()),
      progress_at_(waiting_since_) {}

WindowStream::Window* WindowStream::At(int64_t index) {
  if (index < first_ || index >= first_ + int64_t(windows_.size())) return nullptr;
  return &windows_[index - first_];
}

WindowStream::Window& WindowStream::Ensure(int64_t index) {
  if (windows_.empty()) first_ = index;
  while (index >= first_ + int64_t(windows_.size())) windows_.emplace_back();
  return windows_[index - first_];
}

bool WindowStream::Needed(int64_t index) const {
  const int64_t start = Start(index);
  if (!source_->Ended()) return true;
  const int64_t total = source_->Available();
  // The window before covers a song that ends inside the blend.
  return index == 0 ? start < total : start + overlap_ < total;
}

bool WindowStream::Loaded(int64_t index) const {
  return source_->Ended() ||
         source_->Available() >= Start(index) + window_frames_;
}

void WindowStream::DropPlayed() {
  // The window before the current one is still heard while they blend.
  const int64_t keep = Index(position_) - 1;
  while (!windows_.empty() && first_ < keep) {
    windows_.pop_front();
    ++first_;
  }
}

int64_t WindowStream::Next() {
  if (cancelled_ || controls_.failed || controls_.mix == 0) return -1;
  DropPlayed();
  const int64_t current = Index(position_);
  const int64_t end = current + std::max(3, controls_.ahead + 2);
  for (int64_t i = current; i < end && Needed(i) && Loaded(i); ++i) {
    const Window* window = At(i);
    if (!window || (!window->done && !window->running)) return i;
  }
  const uint64_t revision = controls_.revision;
  for (int64_t i = current + 1; i < end; ++i) {
    const Window* window = At(i);
    if (window && window->done && !window->running &&
        window->revision != revision) {
      return i;
    }
  }
  return -1;
}

int WindowStream::Urgency() {
  std::lock_guard lock(mutex_);
  const int64_t next = Next();
  if (next < 0) return -1;
  const Window* window = At(next);
  // Old vocals are better than none, so replacing them comes last.
  return static_cast<int>(next - Index(position_)) + (started_ ? 0 : 1) +
         (window && window->done ? 100 : 0);
}

bool WindowStream::Take(Job& job) {
  std::lock_guard lock(mutex_);
  const int64_t next = Next();
  if (next < 0) return false;
  const int64_t start = Start(next);
  const int64_t available = source_->Available() - start;
  const int count = static_cast<int>(
      std::clamp<int64_t>(available, 0, window_frames_));
  job.generation = generation_;
  job.window = next;
  job.revision = controls_.revision;
  job.input.assign(static_cast<size_t>(window_frames_) * 2, 0.0f);
  if (count > 0 && !source_->Read(start, count, job.input.data())) return false;
  Ensure(next).running = true;
  return true;
}

void WindowStream::Finish(const Job& job, std::vector<float> vocals) {
  std::lock_guard lock(mutex_);
  progress_at_ = Clock::now();
  if (job.generation == generation_) {
    if (Window* window = At(job.window)) {
      window->running = false;
      // Vocals that are playing are not exchanged under the listener.
      if (!window->done || job.window > Index(position_)) {
        window->vocals = std::move(vocals);
        window->revision = job.revision;
        window->done = true;
      }
    }
  }
  changed_.notify_all();
}

void WindowStream::Abandon(const Job& job) {
  std::lock_guard lock(mutex_);
  if (job.generation == generation_) {
    if (Window* window = At(job.window)) window->running = false;
  }
  changed_.notify_all();
}

bool WindowStream::MustWait(Clock::time_point now) {
  if (controls_.failed || controls_.mix == 0) {
    waiting_ = false;
    return false;
  }
  const int64_t current = Index(position_);
  int ready = 0;
  bool whole = false;
  for (;;) {
    const Window* window = At(current + ready);
    if (window && window->done) {
      ++ready;
      continue;
    }
    whole = !Needed(current + ready);
    break;
  }
  if (started_ && !waiting_ && ready == 0 && !whole && given_up_ != current) {
    ++late_windows_;
    on_late_();
    given_up_ = current;
    if (controls_.hold) {
      waiting_ = true;
      waiting_since_ = progress_at_ = now;
    }
  }
  if (!waiting_) return false;
  const int64_t loaded = source_->Available();
  if (loaded != loaded_before_) {
    loaded_before_ = loaded;
    progress_at_ = now;
  }
  const int wanted = started_ && !controls_.hold ? 0 : controls_.ahead.load();
  if (ready < wanted && !whole && now - progress_at_ < kMaxStall &&
      now - waiting_since_ < kMaxWait) {
    return true;
  }
  if (ready == 0) given_up_ = current;
  waiting_ = false;
  return false;
}

int WindowStream::Read(float* out, int frames) {
  std::unique_lock lock(mutex_);
  for (;;) {
    if (cancelled_) return -1;
    const bool ended = source_->Ended();
    const int64_t available = source_->Available();
    if (position_ >= available && ended) return 0;
    const auto now = Clock::now();
    const bool interrupted = now < interrupted_until_;
    if (position_ < available) {
      if (interrupted || !MustWait(now)) break;
    } else if (interrupted) {
      std::fill(out, out + 2 * static_cast<size_t>(frames), 0.0f);
      return frames;
    }
    on_work_();
    changed_.wait_for(lock, 20ms);
  }
  // The next window may still be missing, so a read ends before it.
  const int offset = static_cast<int>(position_ - Start(Index(position_)));
  const int produced = Produce(out, std::min(frames, step_ - offset));
  lock.unlock();
  on_work_();
  return produced;
}

int WindowStream::Produce(float* out, int frames) {
  const int count = static_cast<int>(
      std::min<int64_t>(frames, source_->Available() - position_));
  if (!source_->Read(position_, count, out)) return -1;
  const float target = controls_.mix / 100.0f;
  const float ramp = static_cast<float>(1 / (kRampSeconds * rate_));
  bool heard = false;
  int at = 0;
  while (at < count) {
    const int64_t index = Index(position_);
    const int offset = static_cast<int>(position_ - Start(index));
    const int length = std::min(count - at, step_ - offset);
    const Window* current = At(index);
    const Window* before = index > 0 ? At(index - 1) : nullptr;
    if (current && !current->done) current = nullptr;
    if (before && !before->done) before = nullptr;
    // A song that ends inside the blend has no window of its own there.
    const bool tail = !current && before && !Needed(index);
    if (!started_) level_ = current ? target : 0;
    started_ = started_ || !(Clock::now() < interrupted_until_);
    for (int i = 0; i < length; ++i) {
      const int place = offset + i;
      const bool blend = before && place < overlap_;
      float left = 0, right = 0;
      float wanted = target;
      if (current) {
        left = current->vocals[2 * static_cast<size_t>(place)];
        right = current->vocals[2 * static_cast<size_t>(place) + 1];
        if (blend) {
          const float fade = static_cast<float>(place) / overlap_;
          const size_t old = 2 * static_cast<size_t>(step_ + place);
          left = before->vocals[old] + fade * (left - before->vocals[old]);
          right = before->vocals[old + 1] +
                  fade * (right - before->vocals[old + 1]);
        }
      } else if (blend) {
        const size_t old = 2 * static_cast<size_t>(step_ + place);
        left = before->vocals[old];
        right = before->vocals[old + 1];
        if (!tail) wanted = 0;
      } else {
        level_ = wanted = 0;
      }
      if (level_ < wanted) {
        level_ = std::min(wanted, level_ + ramp);
      } else if (level_ > wanted) {
        level_ = std::max(wanted, level_ - ramp);
      }
      float* frame = out + 2 * static_cast<size_t>(at + i);
      frame[0] = MixSample(frame[0], left, level_);
      frame[1] = MixSample(frame[1], right, level_);
    }
    heard = heard || current || tail;
    position_ += length;
    at += length;
  }
  active_ = heard && target != 0;
  return count;
}

void WindowStream::Seek(int64_t frame) {
  std::lock_guard lock(mutex_);
  interrupted_until_ = {};
  frame = std::max<int64_t>(frame, 0);
  if (frame == position_) return;
  // A place inside the separated windows plays at once.
  if (started_ && frame >= origin_) {
    const int64_t index = Index(frame);
    const Window* window = At(index);
    const Window* before = At(index - 1);
    if (window && window->done &&
        (index == 0 || frame - Start(index) >= overlap_ ||
         (before && before->done))) {
      position_ = frame;
      waiting_ = false;
      return;
    }
  }
  ++generation_;
  windows_.clear();
  origin_ = frame;
  position_ = frame;
  started_ = false;
  waiting_ = true;
  given_up_ = -1;
  waiting_since_ = progress_at_ = Clock::now();
  active_ = false;
  changed_.notify_all();
}

void WindowStream::Cancel() {
  std::lock_guard lock(mutex_);
  cancelled_ = true;
  active_ = false;
  changed_.notify_all();
}

void WindowStream::Interrupt() {
  std::lock_guard lock(mutex_);
  interrupted_until_ = Clock::now() + 1s;
  changed_.notify_all();
}

}  // namespace vocals
