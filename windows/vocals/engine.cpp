#include "engine.h"

#include <objbase.h>

#include <algorithm>
#include <cstdio>

namespace vocals {
namespace {

using namespace std::chrono_literals;

// A song that decodes this fast gets its exact length.
constexpr auto kDecodeWait = 1500ms;

std::string Quoted(const std::string& text) {
  std::string quoted = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      quoted += '\\';
      quoted += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      quoted += ' ';
    } else {
      quoted += c;
    }
  }
  return quoted + '"';
}

const char* Flag(bool value) { return value ? "true" : "false"; }

}  // namespace

Engine::Engine(std::wstring directory) : directory_(std::move(directory)) {
  // Nothing is separated before a model is open.
  controls_.failed = true;
  LoadTuning();
  std::thread([this] { Setup(); }).detach();
  std::thread([this] { Separate(); }).detach();
}

void Engine::WriteLog(const std::string& line) {
  std::lock_guard lock(mutex_);
  if (log_.size() < 1 << 16) log_ += line + "\n";
}

std::string Engine::TakeLog() {
  std::lock_guard lock(mutex_);
  return std::exchange(log_, {});
}

// Settings.

Tuning Engine::CurrentTuning() {
  std::lock_guard lock(mutex_);
  return tuning_;
}

void Engine::LoadTuning() {
  ValueFile file(directory_ + L"\\settings.txt");
  file.Load();
  const auto number = [&](const char* key, int fallback) {
    const auto found = file.values.find(key);
    return found == file.values.end() ? fallback : atoi(found->second.c_str());
  };
  Tuning t;
  const std::string model = file.values["model"];
  for (const ModelKind* kind : {&kQuality, &kLight}) {
    if (model == kind->id) t.model = kind;
  }
  const auto processor = file.values.find("processor");
  if (processor != file.values.end()) {
    fitted_ = true;
    for (const Processor p :
         {Processor::kAuto, Processor::kCpu, Processor::kGpu, Processor::kNpu}) {
      if (processor->second == ProcessorId(p)) t.processor = p;
    }
  }
  t.max_load = number("maxLoad", t.max_load);
  t.overlap_ms = number("overlapMs", t.overlap_ms);
  t.ahead = number("ahead", t.ahead);
  t.hold = number("hold", t.hold) != 0;
  t.cpu_threads = number("cpuThreads", t.cpu_threads);
  t.cleanup = number("cleanup", t.cleanup);
  tuning_ = t.Clamped();
  controls_.ahead = tuning_.ahead;
  controls_.hold = tuning_.hold;
}

void Engine::SaveTuning(const Tuning& tuning) {
  std::lock_guard lock(mutex_);
  tuning_ = tuning.Clamped();
  fitted_ = true;
  controls_.ahead = tuning_.ahead;
  controls_.hold = tuning_.hold;
  ValueFile file(directory_ + L"\\settings.txt");
  file.values = {
      {"model", tuning_.model ? tuning_.model->id : "auto"},
      {"processor", ProcessorId(tuning_.processor)},
      {"maxLoad", std::to_string(tuning_.max_load)},
      {"overlapMs", std::to_string(tuning_.overlap_ms)},
      {"ahead", std::to_string(tuning_.ahead)},
      {"hold", tuning_.hold ? "1" : "0"},
      {"cpuThreads", std::to_string(tuning_.cpu_threads)},
      {"cleanup", std::to_string(tuning_.cleanup)},
  };
  file.Save();
}

void Engine::SetTuning(const Tuning& tuning) {
  const Tuning before = CurrentTuning();
  SaveTuning(tuning);
  const Tuning after = CurrentTuning();
  if (after.cleanup != before.cleanup) Renew();
  if (CurrentModel() &&
      (after.model != before.model || after.processor != before.processor ||
       after.BudgetMs() != before.BudgetMs() ||
       after.cpu_threads != before.cpu_threads)) {
    Adjust(true);
  }
}

void Engine::SetMix(int mix) {
  mix = std::clamp(mix, -100, 100);
  const int before = controls_.mix.exchange(mix);
  // The cleanup favours the part that is kept.
  if ((mix > 0) != (before > 0) && CurrentTuning().cleanup > 0) Renew();
  songs_wake_.notify_all();
}

void Engine::Renew() {
  const auto model = CurrentModel();
  // A slow processor has no time to separate the same windows again.
  if (model && model->last_ms() <= CurrentTuning().StepMs() / 4) {
    ++controls_.revision;
  }
}

void Engine::SetFfmpeg(std::wstring path) {
  std::lock_guard lock(mutex_);
  ffmpeg_ = std::move(path);
}

std::shared_ptr<Model> Engine::CurrentModel() {
  std::lock_guard lock(mutex_);
  return model_;
}

// Choosing and opening a model, on the setup thread.

int64_t Engine::Enqueue(std::function<void()> task) {
  std::lock_guard lock(setup_mutex_);
  tasks_.emplace_back(++last_ticket_, std::move(task));
  setup_wake_.notify_all();
  return last_ticket_;
}

void Engine::Setup() {
  CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  auto store = std::make_shared<ModelStore>(
      directory_, [this](const std::string& line) { WriteLog(line); });
  {
    std::lock_guard lock(mutex_);
    store_ = std::move(store);
  }
  for (;;) {
    std::pair<int64_t, std::function<void()>> task;
    {
      std::unique_lock lock(setup_mutex_);
      setup_wake_.wait(lock, [this] { return !tasks_.empty() || late_; });
      if (!tasks_.empty()) {
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
    }
    std::string error;
    try {
      if (task.second) {
        task.second();
      } else {
        late_ = false;
        ReportLate();
      }
    } catch (const std::exception& failure) {
      error = failure.what();
      WriteLog("setup failed: " + error);
    }
    {
      std::lock_guard lock(mutex_);
      error_ = error;
      if (model_ && error.empty()) controls_.failed = false;
    }
    downloading_ = -1;
    if (task.second) finished_ = task.first;
  }
}

int64_t Engine::Prepare() {
  preparing_ = true;
  return Enqueue([this] {
    struct Done {
      std::atomic<bool>& flag;
      ~Done() { flag = false; }
    } done{preparing_};
    Arrange(false);
    bool fitted;
    {
      std::lock_guard lock(mutex_);
      fitted = fitted_;
    }
    if (!fitted) FitTuning();
  });
}

int64_t Engine::MeasureAgain() {
  if (!CurrentModel()) return 0;
  adjusting_ = true;
  return Enqueue([this] {
    struct Done {
      std::atomic<bool>& flag;
      ~Done() { flag = false; }
    } done{adjusting_};
    store_->ForgetMeasurements();
    Tuning defaults;
    defaults.cleanup = CurrentTuning().cleanup;
    SaveTuning(defaults);
    Arrange(true);
    FitTuning();
  });
}

void Engine::Adjust(bool forget_observed) {
  adjusting_ = true;
  Enqueue([this, forget_observed] {
    struct Done {
      std::atomic<bool>& flag;
      ~Done() { flag = false; }
    } done{adjusting_};
    if (forget_observed) store_->ForgetObserved();
    Arrange(false);
  });
}

void Engine::Fetch(const ModelKind& kind) {
  FetchModel(kind, directory_,
             [this](float progress) { downloading_ = progress; });
  downloading_ = -1;
}

void Engine::Arrange(bool thorough) {
  for (int round = 0; round < 8; ++round) {
    const Tuning tuning = CurrentTuning();
    const Plan plan = store_->MakePlan(tuning);
    const ModelKind& kind = *plan.kind;
    if (!plan.use) {
      Fetch(kind);
      store_->Calibrate(kind, tuning, thorough);
      continue;
    }
    const Backend backend = plan.use->backend;
    const int threads = tuning.Threads(store_->cores());
    const auto current = CurrentModel();
    if (current && &current->kind() == &kind && current->backend() == backend &&
        (backend != Backend::kCpu || current->threads() == threads)) {
      return;
    }
    Fetch(kind);
    std::shared_ptr<Model> opened;
    try {
      opened = std::make_shared<Model>(*store_, kind, backend, threads,
                                       [this] { Adjust(false); });
    } catch (const std::exception& error) {
      if (backend == Backend::kCpu) throw;
      WriteLog(std::string(BackendId(backend)) + " did not open: " + error.what());
      store_->Refuse(kind, backend);
      continue;
    }
    WriteLog(std::string("opened ") + kind.id + " on " + BackendId(backend));
    {
      std::lock_guard lock(mutex_);
      model_ = std::move(opened);
    }
    if (current) ++controls_.revision;
    songs_wake_.notify_all();
    return;
  }
}

void Engine::FitTuning() {
  Tuning tuning = CurrentTuning();
  auto model = CurrentModel();
  if (!model) return;
  if (model->backend() == Backend::kCpu) {
    const int cores = store_->cores();
    int best = tuning.Threads(cores);
    int64_t best_ms = store_->TimeThreads(model->kind(), best);
    for (const int threads : {2, 6, cores}) {
      if (threads > cores || threads == best) continue;
      const int64_t ms = store_->TimeThreads(model->kind(), threads);
      // More threads must be worth the heat.
      if (threads > best ? ms * 10 < best_ms * 9 : ms <= best_ms) {
        best = threads;
        best_ms = ms;
      }
    }
    if (best != tuning.Threads(cores)) {
      tuning.cpu_threads = best;
      SaveTuning(tuning);
      Arrange(false);
      tuning = CurrentTuning();
      model = CurrentModel();
    }
  }
  const Times times = store_->TimesOf(model->kind(), tuning);
  const auto time = times.find(model->backend());
  if (time != times.end() && time->second >= 0) {
    SaveTuning(tuning.Fitted(time->second));
  }
}

void Engine::ReportLate() {
  const Tuning tuning = CurrentTuning();
  const auto model = CurrentModel();
  if (!model || tuning.model) return;
  const Measurement recent{model->backend(), model->recent_ms()};
  if (recent.wall_ms <= 0 || recent.Cost() <= tuning.BudgetMs()) return;
  if (!store_->Observe(model->kind(), recent)) return;
  adjusting_ = true;
  try {
    Arrange(false);
  } catch (...) {
    adjusting_ = false;
    throw;
  }
  adjusting_ = false;
}

// Songs.

int64_t Engine::Open(const std::wstring& input, const std::wstring& headers) {
  std::wstring ffmpeg;
  {
    std::lock_guard lock(mutex_);
    ffmpeg = ffmpeg_;
  }
  Song song;
  song.source = std::make_shared<FfmpegSource>(ffmpeg, input, headers);
  song.opened = Clock::now();
  std::lock_guard lock(songs_mutex_);
  songs_.emplace(++last_song_, std::move(song));
  return last_song_;
}

SourceStatus Engine::Format(int64_t id, int& rate, int64_t& frames) {
  const int overlap = CurrentTuning().overlap_ms;
  std::lock_guard lock(songs_mutex_);
  const auto found = songs_.find(id);
  if (found == songs_.end()) return SourceStatus::kFailed;
  Song& song = found->second;
  const SourceStatus status = song.source->status();
  if (status != SourceStatus::kReady) return status;
  if (song.frames < 0) {
    if (!song.source->Ended() && Clock::now() - song.opened < kDecodeWait) {
      return SourceStatus::kOpening;
    }
    song.frames = song.source->DeclaredFrames();
    // The player could not seek in a song without a length.
    if (song.frames <= 0) return SourceStatus::kUnsupported;
    song.prepared = NewStream(song, overlap);
    song.prepared_overlap = overlap;
  }
  rate = song.source->rate();
  frames = song.frames;
  return status;
}

void Engine::Close(int64_t id) {
  // The decoder stops here, outside of the lock.
  std::shared_ptr<FfmpegSource> source;
  std::lock_guard lock(songs_mutex_);
  const auto found = songs_.find(id);
  if (found == songs_.end()) return;
  source = found->second.source;
  songs_.erase(found);
}

void Engine::Interrupt(int64_t id) {
  std::lock_guard lock(songs_mutex_);
  const auto found = songs_.find(id);
  if (found == songs_.end()) return;
  for (const auto& weak : found->second.streams) {
    if (const auto stream = weak.lock()) stream->Interrupt();
  }
}

std::shared_ptr<WindowStream> Engine::Play(int64_t id, int64_t& frames) {
  int rate = 0;
  if (Format(id, rate, frames) != SourceStatus::kReady) return nullptr;
  const int overlap = CurrentTuning().overlap_ms;
  std::lock_guard lock(songs_mutex_);
  const auto found = songs_.find(id);
  if (found == songs_.end()) return nullptr;
  Song& song = found->second;
  auto stream = std::move(song.prepared);
  if (!stream || song.prepared_overlap != overlap) {
    stream = NewStream(song, overlap);
  }
  return stream;
}

std::shared_ptr<WindowStream> Engine::NewStream(Song& song, int overlap) {
  auto stream = std::make_shared<WindowStream>(
      song.source, controls_, overlap,
      [this] {
        work_ = true;
        songs_wake_.notify_one();
      },
      [this] {
        late_ = true;
        setup_wake_.notify_one();
      });
  song.streams.push_back(stream);
  work_ = true;
  songs_wake_.notify_one();
  return stream;
}

void Engine::Separate() {
  CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  for (;;) {
    std::shared_ptr<WindowStream> chosen;
    {
      std::unique_lock lock(songs_mutex_);
      // The readers signal without the lock, so a signal can be missed.
      songs_wake_.wait_for(lock, songs_.empty() ? 1000ms : 50ms,
                           [this] { return work_.load(); });
      work_ = false;
      int soonest = 0;
      for (auto& [id, song] : songs_) {
        std::erase_if(song.streams, [](const auto& weak) { return weak.expired(); });
        for (const auto& weak : song.streams) {
          const auto stream = weak.lock();
          int urgency = stream ? stream->Urgency() : -1;
          // The song that plays goes before the one queued after it.
          if (urgency >= 0 && stream == song.prepared) ++urgency;
          if (urgency >= 0 && (!chosen || urgency < soonest)) {
            chosen = stream;
            soonest = urgency;
          }
        }
      }
    }
    const auto model = CurrentModel();
    if (!chosen || !model) continue;
    SeparateJob(*chosen, *model);
    work_ = true;
  }
}

void Engine::SeparateJob(WindowStream& stream, Model& model) {
  Job job;
  if (!stream.Take(job)) return;
  try {
    const Tuning tuning = CurrentTuning();
    const int rate = stream.rate();
    bool mono = true;
    for (size_t i = 0; mono && i < job.input.size(); i += 2) {
      mono = job.input[i] == job.input[i + 1];
    }
    std::vector<float> vocals;
    const bool keep_vocals = controls_.mix > 0;
    if (rate == kModelRate) {
      model.Separate(job.input, vocals, tuning.CleanupAmount(), keep_vocals);
    } else {
      auto found = resamplers_.find(rate);
      if (found == resamplers_.end()) {
        found = resamplers_
                    .emplace(rate, std::pair(Resampler(rate, kModelRate),
                                             Resampler(kModelRate, rate)))
                    .first;
      }
      std::vector<float> input(static_cast<size_t>(kFrames) * 2), separated;
      found->second.first.Process(job.input, input);
      model.Separate(input, separated, tuning.CleanupAmount(), keep_vocals);
      vocals.resize(job.input.size());
      found->second.second.Process(separated, vocals);
    }
    if (mono) {
      for (size_t i = 0; i < vocals.size(); i += 2) {
        vocals[i] = vocals[i + 1] = (vocals[i] + vocals[i + 1]) / 2;
      }
    }
    stream.Finish(job, std::move(vocals));
  } catch (const std::exception& failure) {
    // The song goes on unchanged.
    controls_.failed = true;
    stream.Abandon(job);
    WriteLog(std::string("separation failed: ") + failure.what());
    std::lock_guard lock(mutex_);
    error_ = failure.what();
  }
}

std::string Engine::State() {
  bool active = false;
  const char* supported = "null";
  {
    std::lock_guard lock(songs_mutex_);
    for (const auto& [id, song] : songs_) {
      for (const auto& weak : song.streams) {
        const auto stream = weak.lock();
        active = active || (stream && stream->active());
      }
    }
    const auto last = songs_.find(last_song_);
    if (last != songs_.end()) {
      const SourceStatus status = last->second.source->status();
      if (status == SourceStatus::kReady) supported = "true";
      if (status == SourceStatus::kUnsupported) supported = "false";
    }
  }
  std::shared_ptr<ModelStore> store;
  std::shared_ptr<Model> model;
  Tuning tuning;
  std::string error;
  {
    std::lock_guard lock(mutex_);
    store = store_;
    model = model_;
    tuning = tuning_;
    error = error_;
  }
  const bool ready = model != nullptr;
  std::string json = std::string("{\"ready\":") + Flag(ready);
  const auto add = [&](const char* key, const std::string& value) {
    json += std::string(",\"") + key + "\":" + value;
  };
  const bool installed =
      store && ModelInstalled(*store->MakePlan(tuning).kind, directory_);
  add("installed", Flag(installed));
  add("preparing", Flag(preparing_));
  add("adjusting", Flag(adjusting_));
  const float downloading = downloading_;
  add("downloading", downloading < 0 ? "null" : std::to_string(downloading));
  add("error", error.empty() ? "null" : Quoted(error));
  add("mix", std::to_string(controls_.mix));
  add("formatSupported", supported);
  add("active", Flag(active));
  add("backend", ready ? Quoted(BackendId(model->backend())) : "null");
  add("model", ready ? Quoted(model->kind().id) : "null");
  add("windowMs", std::to_string(!ready                  ? 0
                                 : model->recent_ms() > 0 ? model->recent_ms()
                                                          : model->last_ms()));
  add("stepMs", std::to_string(tuning.StepMs()));
  add("maxOverlapMs", std::to_string(kMaxOverlapMs));
  std::string processors, times;
  if (ready) {
    processors = "\"cpu\",\"auto\"";
    for (const Backend backend : store->accelerators()) {
      processors += backend == Backend::kGpu ? ",\"gpu\"" : ",\"npu\"";
    }
    for (const auto& [backend, ms] : store->TimesOf(model->kind(), tuning)) {
      if (!times.empty()) times += ',';
      times += Quoted(BackendId(backend)) + ":" + std::to_string(ms);
    }
  }
  add("processors", "[" + processors + "]");
  add("times", "{" + times + "}");
  add("cores", std::to_string(std::max(1u, std::thread::hardware_concurrency())));
  add("tuning", std::string("{\"model\":") +
                    Quoted(tuning.model ? tuning.model->id : "auto") +
                    ",\"processor\":" + Quoted(ProcessorId(tuning.processor)) +
                    ",\"maxLoad\":" + std::to_string(tuning.max_load) +
                    ",\"overlapMs\":" + std::to_string(tuning.overlap_ms) +
                    ",\"ahead\":" + std::to_string(tuning.ahead) +
                    ",\"hold\":" + Flag(tuning.hold) +
                    ",\"cpuThreads\":" + std::to_string(tuning.cpu_threads) +
                    ",\"cleanup\":" + std::to_string(tuning.cleanup) + "}");
  return json + "}";
}

}  // namespace vocals
