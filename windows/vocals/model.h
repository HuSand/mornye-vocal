#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "dsp.h"
#include "tuning.h"

namespace vocals {

using Log = std::function<void(const std::string&)>;

// One opened model on one processor, run by Windows ML.
class Session {
 public:
  virtual ~Session() = default;
  // Replaces the spectrum in tensor by the model's answer. Throws when the
  // processor fails.
  virtual void Run(std::vector<float>& tensor) = 0;
};

// The accelerators of this computer that could run a model.
std::vector<Backend> FindAccelerators();
// Names the graphics hardware, its drivers and the runtime: the results of the
// speed test hold for these only.
std::string DescribeRuntime();
std::unique_ptr<Session> OpenSession(const std::wstring& path,
                                     const ModelKind& kind, Backend backend,
                                     int threads);

// Fetches the file of kind when it is not there. Throws when it cannot.
void FetchModel(const ModelKind& kind, const std::wstring& directory,
                const std::function<void(float)>& progress);
bool ModelInstalled(const ModelKind& kind, const std::wstring& directory);

// Small files of key=value lines.
class ValueFile {
 public:
  explicit ValueFile(std::wstring path);
  std::map<std::string, std::string> values;
  void Load();
  void Save() const;

 private:
  std::wstring path_;
};

class ModelStore;

// A model in use: spectrum in, vocals out.
class Model {
 public:
  Model(ModelStore& store, const ModelKind& kind, Backend backend, int threads,
        std::function<void()> on_demoted);

  // Both hold kFrames of interleaved stereo.
  void Separate(const std::vector<float>& stereo, std::vector<float>& vocals,
                float cleanup, bool keep_vocals);

  const ModelKind& kind() const { return kind_; }
  Backend backend() const { return backend_; }
  int threads() const { return threads_; }
  int64_t last_ms() const { return last_ms_; }
  // The usual time once the processor is warm, else 0.
  int64_t recent_ms() const { return recent_ms_; }

 private:
  ModelStore& store_;
  const ModelKind& kind_;
  std::atomic<Backend> backend_;
  const int threads_;
  const std::function<void()> on_demoted_;
  std::unique_ptr<Session> session_;
  Spectrum spectrum_;
  std::vector<float> features_, mixture_;
  std::atomic<int64_t> last_ms_{0}, recent_ms_{0};
  int64_t average_ms_ = 0;
  int runs_ = 0;
};

// The model files and what is known about their speed on this computer.
class ModelStore {
 public:
  ModelStore(std::wstring directory, Log log);

  const std::wstring& directory() const { return directory_; }
  const std::vector<Backend>& accelerators() const { return accelerators_; }
  int cores() const { return cores_; }

  Plan MakePlan(const Tuning& tuning);
  Times TimesOf(const ModelKind& kind, const Tuning& tuning);
  // Whether the time was not known yet.
  bool Observe(const ModelKind& kind, const Measurement& measurement);
  void ForgetObserved();
  void ForgetMeasurements();
  void Refuse(const ModelKind& kind, Backend backend);

  std::unique_ptr<Session> Open(const ModelKind& kind, Backend backend,
                                int threads);
  // Times the processors. Stops at the first one that is good enough, unless
  // thorough.
  void Calibrate(const ModelKind& kind, const Tuning& tuning, bool thorough);
  int64_t TimeThreads(const ModelKind& kind, int threads);

 private:
  std::wstring PathOf(const ModelKind& kind) const;
  Times Known(const ModelKind& kind, int threads) const;
  void Keep(const ModelKind& kind, Backend backend, int threads, int64_t ms);
  void MarkPending(const std::string& entry);

  const std::wstring directory_;
  const Log log_;
  const int cores_;
  std::vector<Backend> accelerators_;
  mutable std::mutex mutex_;
  ValueFile cache_;
  std::map<std::string, Measurement> observed_;
};

}  // namespace vocals
