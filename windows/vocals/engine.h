#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ffmpeg_source.h"
#include "model.h"
#include "stream.h"
#include "tuning.h"

namespace vocals {

// Owns the model, the settings and the songs. It mirrors VocalSeparation.kt of
// the Android app. It lives as long as the app.
class Engine {
 public:
  explicit Engine(std::wstring directory);

  // Both give a ticket for Finished.
  int64_t Prepare();
  int64_t MeasureAgain();
  bool Finished(int64_t ticket) const { return ticket <= finished_; }

  void SetMix(int mix);
  void SetTuning(const Tuning& tuning);
  void SetFfmpeg(std::wstring path);
  // JSON with the keys the Android app reports.
  std::string State();
  std::string TakeLog();

  int64_t Open(const std::wstring& input, const std::wstring& headers);
  SourceStatus Format(int64_t id, int& rate, int64_t& frames);
  void Close(int64_t id);
  void Interrupt(int64_t id);
  // A reader from the start of the song, or null.
  std::shared_ptr<WindowStream> Play(int64_t id, int64_t& frames);

 private:
  using Clock = std::chrono::steady_clock;
  struct Song {
    std::shared_ptr<FfmpegSource> source;
    Clock::time_point opened;
    int64_t frames = -1;
    std::vector<std::weak_ptr<WindowStream>> streams;
    // Separates the start before the player asks, so a queued song follows
    // without a gap. The first Play takes it.
    std::shared_ptr<WindowStream> prepared;
    int prepared_overlap = 0;
  };

  // Needs songs_mutex_.
  std::shared_ptr<WindowStream> NewStream(Song& song, int overlap);

  void WriteLog(const std::string& line);
  int64_t Enqueue(std::function<void()> task);
  void Setup();
  void Separate();
  void SeparateJob(WindowStream& stream, Model& model);

  Tuning CurrentTuning();
  void SaveTuning(const Tuning& tuning);
  void LoadTuning();
  std::shared_ptr<Model> CurrentModel();
  void Renew();
  void Adjust(bool forget_observed);
  void Arrange(bool thorough);
  void FitTuning();
  void Fetch(const ModelKind& kind);
  void ReportLate();

  const std::wstring directory_;
  Controls controls_;
  std::atomic<int64_t> finished_{0};
  std::atomic<bool> preparing_{false}, adjusting_{false}, late_{false};
  // Negative when nothing downloads.
  std::atomic<float> downloading_{-1};

  std::mutex mutex_;
  std::shared_ptr<ModelStore> store_;
  std::shared_ptr<Model> model_;
  Tuning tuning_;
  bool fitted_ = false;
  std::string error_, log_;
  std::wstring ffmpeg_;

  std::mutex setup_mutex_;
  std::condition_variable setup_wake_;
  std::deque<std::pair<int64_t, std::function<void()>>> tasks_;
  int64_t last_ticket_ = 0;

  std::mutex songs_mutex_;
  std::condition_variable songs_wake_;
  std::atomic<bool> work_{false};
  std::map<int64_t, Song> songs_;
  int64_t last_song_ = 0;
  std::map<int, std::pair<Resampler, Resampler>> resamplers_;
};

}  // namespace vocals
