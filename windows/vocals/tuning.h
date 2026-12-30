#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

// The user's settings and the choice of a model and processor. It mirrors
// VocalTuning.kt of the Android app.
namespace vocals {

struct ModelKind {
  const char* id;
  const wchar_t* file_name;
  int64_t bytes;
  const char* sha256;
  int fft_size;
  int bins;
  float compensation;
  // Whether the model gives the accompaniment instead of the vocals.
  bool instrumental;
};

// The better sounding model, then the lighter one.
extern const ModelKind kQuality;
extern const ModelKind kLight;

enum class Backend { kCpu, kGpu, kNpu };
const char* BackendId(Backend backend);

enum class Processor { kAuto, kCpu, kGpu, kNpu };
const char* ProcessorId(Processor processor);

// A processor that cannot run a model, in place of its time.
constexpr int64_t kRefused = -1;
// Milliseconds of song in one window.
constexpr int kWindowMs = 5921;
// The longest blend: about half a window, so each moment is heard mostly
// from the middle of a window. The model is worst at the edges.
constexpr int kMaxOverlapMs = 3000;

struct Tuning {
  // Null picks the model by speed.
  const ModelKind* model = nullptr;
  Processor processor = Processor::kAuto;
  int max_load = 60;
  int overlap_ms = 1000;
  int ahead = 1;
  bool hold = true;
  int cpu_threads = 0;
  int cleanup = 30;

  bool operator==(const Tuning&) const = default;

  // Milliseconds of song that one window adds.
  int StepMs() const {
    return kWindowMs - std::min(overlap_ms, kWindowMs / 2);
  }
  int64_t BudgetMs() const { return int64_t(StepMs()) * max_load / 100; }
  float CleanupAmount() const { return 4.0f * cleanup * cleanup / 10000.0f; }
  int Threads(int cores) const;
  Tuning Clamped() const;
  // The timing that suits a window taking window_ms.
  Tuning Fitted(int64_t window_ms) const;
};

using Times = std::map<Backend, int64_t>;

struct Measurement {
  Backend backend = Backend::kCpu;
  int64_t wall_ms = 0;
  // The GPU also draws the screen, so its time counts twice.
  int64_t Cost() const {
    return backend == Backend::kGpu ? 2 * wall_ms : wall_ms;
  }
};

struct BestBackend {
  Measurement measurement;
  // Whether every processor that may run the model was timed.
  bool complete = false;
};

// The accelerators of available that the user allows, best first.
std::vector<Backend> Candidates(Processor processor,
                                const std::vector<Backend>& available);

std::optional<BestBackend> ChooseBackend(const Times& times,
                                         Processor processor,
                                         const std::vector<Backend>& available);

struct Plan {
  const ModelKind* kind = nullptr;
  // Unset when the model must be timed first.
  std::optional<Measurement> use;
};

// The best sounding model that stays within the load limit, or the fastest.
Plan PlanModel(const Tuning& tuning, const std::map<const ModelKind*, Times>& times,
               const std::vector<Backend>& available);

}  // namespace vocals
