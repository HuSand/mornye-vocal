#include "model.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <thread>

namespace vocals {
namespace {

// Raise this when the choice of a processor changes, to time them again.
constexpr char kPolicy[] = "1";
// A processor that ended the app this often is not tried again.
constexpr int kStrikesOut = 3;
// Times that leave no need to look for a faster processor. The GPU takes far
// less power than the CPU, and testing it here takes about a second.
constexpr int64_t kCpuEnough = 300;
constexpr int64_t kAcceleratorEnough = 3000;

using Clock = std::chrono::steady_clock;

int64_t Since(Clock::time_point start) {
  return std::max<int64_t>(
      1, std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start)
             .count());
}

bool Finite(const std::vector<float>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](float v) { return std::isfinite(v); });
}

// A made-up song: a voice, a chord and noise.
std::vector<float> CalibrationTensor(const ModelKind& kind) {
  std::vector<float> stereo(static_cast<size_t>(kFrames) * 2);
  uint32_t noise = 0x2545F491;
  const auto wave = [](double hertz, double t) {
    return std::sin(2 * std::numbers::pi * hertz * t);
  };
  for (int i = 0; i < kFrames; ++i) {
    const double t = double(i) / kModelRate;
    noise ^= noise << 13;
    noise ^= noise >> 17;
    noise ^= noise << 5;
    const double n = (noise & 0xffff) / 65536.0 - 0.5;
    const double voice = 0.25 * wave(220, t) * (0.6 + 0.4 * wave(5, t));
    const double chord = 0.15 * (wave(110, t) + wave(330, t) + wave(554, t));
    stereo[2 * size_t(i)] = float(voice + chord + 0.02 * n);
    stereo[2 * size_t(i) + 1] = float(voice + 0.8 * chord - 0.02 * n);
  }
  Spectrum spectrum(kind.fft_size, kind.bins);
  std::vector<float> tensor(spectrum.tensor_size());
  spectrum.Forward(stereo.data(), tensor.data());
  return tensor;
}

bool SameAnswer(const std::vector<float>& a, const std::vector<float>& b) {
  double product = 0, power_a = 0, power_b = 0, difference = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(b[i])) return false;
    product += double(a[i]) * b[i];
    power_a += double(a[i]) * a[i];
    power_b += double(b[i]) * b[i];
    difference += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
  }
  if (power_a <= 0 || power_b <= 0) return false;
  return product / std::sqrt(power_a * power_b) >= 0.995 &&
         std::sqrt(difference / power_a) <= 0.08;
}

std::string Name(const ModelKind& kind, Backend backend) {
  return std::string(kind.id) + "." + BackendId(backend);
}

}  // namespace

ValueFile::ValueFile(std::wstring path) : path_(std::move(path)) {}

void ValueFile::Load() {
  std::ifstream file{std::filesystem::path(path_)};
  std::string line;
  while (std::getline(file, line)) {
    const size_t at = line.find('=');
    if (at != std::string::npos) values[line.substr(0, at)] = line.substr(at + 1);
  }
}

void ValueFile::Save() const {
  std::error_code error;
  const std::filesystem::path path(path_);
  std::filesystem::create_directories(path.parent_path(), error);
  std::filesystem::path fresh = path;
  fresh += L".new";
  {
    std::ofstream file(fresh, std::ios::trunc);
    for (const auto& [key, value] : values) file << key << '=' << value << '\n';
    if (!file.flush()) return;
  }
  MoveFileExW(fresh.c_str(), path.c_str(),
              MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
}

Model::Model(ModelStore& store, const ModelKind& kind, Backend backend,
             int threads, std::function<void()> on_demoted)
    : store_(store),
      kind_(kind),
      backend_(backend),
      threads_(threads),
      on_demoted_(std::move(on_demoted)),
      session_(store.Open(kind, backend, threads)),
      spectrum_(kind.fft_size, kind.bins),
      features_(spectrum_.tensor_size()) {}

void Model::Separate(const std::vector<float>& stereo, std::vector<float>& vocals,
                     float cleanup, bool keep_vocals) {
  const auto start = Clock::now();
  vocals.resize(stereo.size());
  spectrum_.Forward(stereo.data(), features_.data());
  if (cleanup > 0) mixture_ = features_;
  try {
    session_->Run(features_);
    if (!Finite(features_)) throw std::runtime_error("the model gave no numbers");
  } catch (const std::exception&) {
    if (backend_ == Backend::kCpu) throw;
    store_.Refuse(kind_, backend_);
    session_.reset();
    session_ = store_.Open(kind_, Backend::kCpu, threads_);
    backend_ = Backend::kCpu;
    runs_ = 0;
    recent_ms_ = 0;
    spectrum_.Forward(stereo.data(), features_.data());
    session_->Run(features_);
    if (!Finite(features_)) throw std::runtime_error("the model gave no numbers");
    on_demoted_();
  }
  spectrum_.Inverse(features_.data(), vocals.data(), kind_.compensation,
                    kind_.instrumental);
  if (kind_.instrumental) {
    for (size_t i = 0; i < vocals.size(); ++i) vocals[i] = stereo[i] - vocals[i];
  }
  if (cleanup > 0) {
    spectrum_.Forward(vocals.data(), features_.data());
    CleanResidue(mixture_.data(), features_.data(), features_.size(), keep_vocals,
                 cleanup);
    spectrum_.Inverse(features_.data(), vocals.data());
  }
  const int64_t elapsed = Since(start);
  last_ms_ = elapsed;
  ++runs_;
  average_ms_ = runs_ == 1 ? elapsed : (3 * average_ms_ + elapsed) / 4;
  if (runs_ >= 3) recent_ms_ = average_ms_;
}

ModelStore::ModelStore(std::wstring directory, Log log)
    : directory_(std::move(directory)),
      log_(std::move(log)),
      cores_(std::max(1u, std::thread::hardware_concurrency())),
      accelerators_(FindAccelerators()),
      cache_(directory_ + L"\\speed.txt") {
  cache_.Load();
  const std::string runtime = DescribeRuntime() + ", policy " + kPolicy;
  if (cache_.values["runtime"] != runtime) {
    cache_.values.clear();
    cache_.values["runtime"] = runtime;
  }
  // The app ended while it tried a processor.
  const std::string pending = cache_.values["pending"];
  if (!pending.empty()) {
    std::string& strikes = cache_.values["strikes." + pending];
    const int count = atoi(strikes.c_str()) + 1;
    strikes = std::to_string(count);
    if (count >= kStrikesOut) cache_.values["time." + pending] = "-1";
    cache_.values["pending"].clear();
    cache_.Save();
  }
  log_(runtime + ", cores " + std::to_string(cores_));
}

std::wstring ModelStore::PathOf(const ModelKind& kind) const {
  return directory_ + L"\\" + kind.file_name;
}

Times ModelStore::Known(const ModelKind& kind, int threads) const {
  std::lock_guard lock(mutex_);
  Times times;
  for (const Backend backend : {Backend::kCpu, Backend::kGpu, Backend::kNpu}) {
    std::string key = "time." + Name(kind, backend);
    if (backend == Backend::kCpu) key += "." + std::to_string(threads);
    const auto found = cache_.values.find(key);
    if (found != cache_.values.end()) times[backend] = atoll(found->second.c_str());
  }
  return times;
}

void ModelStore::Keep(const ModelKind& kind, Backend backend, int threads,
                      int64_t ms) {
  std::lock_guard lock(mutex_);
  std::string key = "time." + Name(kind, backend);
  if (backend == Backend::kCpu) key += "." + std::to_string(threads);
  cache_.values[key] = std::to_string(ms);
  cache_.Save();
  log_(key + " = " + std::to_string(ms) + " ms");
}

void ModelStore::MarkPending(const std::string& entry) {
  std::lock_guard lock(mutex_);
  cache_.values["pending"] = entry;
  cache_.Save();
}

Times ModelStore::TimesOf(const ModelKind& kind, const Tuning& tuning) {
  Times times = Known(kind, tuning.Threads(cores_));
  std::lock_guard lock(mutex_);
  for (auto& [backend, ms] : times) {
    const auto found = observed_.find(Name(kind, backend));
    if (ms >= 0 && found != observed_.end()) ms = found->second.wall_ms;
  }
  return times;
}

Plan ModelStore::MakePlan(const Tuning& tuning) {
  return PlanModel(tuning,
                   {{&kQuality, TimesOf(kQuality, tuning)},
                    {&kLight, TimesOf(kLight, tuning)}},
                   accelerators_);
}

bool ModelStore::Observe(const ModelKind& kind, const Measurement& measurement) {
  std::lock_guard lock(mutex_);
  return observed_.emplace(Name(kind, measurement.backend), measurement).second;
}

void ModelStore::ForgetObserved() {
  std::lock_guard lock(mutex_);
  observed_.clear();
}

void ModelStore::ForgetMeasurements() {
  std::lock_guard lock(mutex_);
  observed_.clear();
  std::erase_if(cache_.values, [](const auto& entry) {
    return entry.first.starts_with("time.") ||
           entry.first.starts_with("strikes.");
  });
  cache_.Save();
}

void ModelStore::Refuse(const ModelKind& kind, Backend backend) {
  Keep(kind, backend, 0, kRefused);
}

std::unique_ptr<Session> ModelStore::Open(const ModelKind& kind, Backend backend,
                                          int threads) {
  if (backend == Backend::kCpu) {
    return OpenSession(PathOf(kind), kind, backend, threads);
  }
  MarkPending(Name(kind, backend));
  try {
    auto session = OpenSession(PathOf(kind), kind, backend, threads);
    // The first run compiles the model, which takes seconds.
    std::vector<float> silence(static_cast<size_t>(4) * kind.bins * kTimeSteps);
    session->Run(silence);
    MarkPending("");
    return session;
  } catch (...) {
    MarkPending("");
    throw;
  }
}

int64_t ModelStore::TimeThreads(const ModelKind& kind, int threads) {
  const Times known = Known(kind, threads);
  if (known.contains(Backend::kCpu)) return known.at(Backend::kCpu);
  const auto session = Open(kind, Backend::kCpu, threads);
  std::vector<float> tensor = CalibrationTensor(kind);
  const auto start = Clock::now();
  session->Run(tensor);
  const int64_t ms = Since(start);
  Keep(kind, Backend::kCpu, threads, ms);
  return ms;
}

void ModelStore::Calibrate(const ModelKind& kind, const Tuning& tuning,
                           bool thorough) {
  const int threads = tuning.Threads(cores_);
  const std::vector<float> input = CalibrationTensor(kind);
  std::vector<float> reference = input;
  {
    const auto session = Open(kind, Backend::kCpu, threads);
    const auto start = Clock::now();
    session->Run(reference);
    Keep(kind, Backend::kCpu, threads, Since(start));
  }
  const auto candidates =
      thorough ? accelerators_ : Candidates(tuning.processor, accelerators_);
  for (const Backend backend : candidates) {
    const Times known = Known(kind, threads);
    if (known.contains(backend)) continue;
    const auto best = ChooseBackend(known, tuning.processor, accelerators_);
    if (!thorough && best) {
      const int64_t enough = best->measurement.backend == Backend::kCpu
                                 ? kCpuEnough
                                 : kAcceleratorEnough;
      if (best->measurement.Cost() <= std::min(enough, tuning.BudgetMs())) return;
    }
    int64_t fastest = kRefused;
    try {
      const auto session = Open(kind, backend, threads);
      MarkPending(Name(kind, backend));
      for (int run = 0; run < 2; ++run) {
        std::vector<float> output = input;
        const auto start = Clock::now();
        session->Run(output);
        const int64_t ms = Since(start);
        if (!SameAnswer(reference, output)) {
          throw std::runtime_error("the answer is wrong");
        }
        fastest = fastest < 0 ? ms : std::min(fastest, ms);
      }
    } catch (const std::exception& error) {
      fastest = kRefused;
      log_(Name(kind, backend) + " refused: " + error.what());
    }
    MarkPending("");
    Keep(kind, backend, threads, fastest);
  }
}

}  // namespace vocals
