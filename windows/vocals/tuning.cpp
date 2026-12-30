#include "tuning.h"

#include <algorithm>

namespace vocals {

const ModelKind kQuality{
    "quality",
    L"UVR-MDX-NET-Inst_HQ_4.onnx",
    59074342,
    "3c4b5b9b05090fdf238f38ba5046813982d50e2a652e9cb3324ea79720c3c9c8",
    5120,
    2560,
    1.019f,
    true};
const ModelKind kLight{
    "light",
    L"UVR_MDXNET_3_9662.onnx",
    29704436,
    "e02220e80d8253f4c2209f8924298b2b686bbdf2868b788ff5500fb9bd94aadc",
    6144,
    2048,
    1.035f,
    false};

const char* BackendId(Backend backend) {
  switch (backend) {
    case Backend::kGpu:
      return "directml-gpu";
    case Backend::kNpu:
      return "directml-npu";
    default:
      return "cpu";
  }
}

const char* ProcessorId(Processor processor) {
  switch (processor) {
    case Processor::kCpu:
      return "cpu";
    case Processor::kGpu:
      return "gpu";
    case Processor::kNpu:
      return "npu";
    default:
      return "auto";
  }
}

int Tuning::Threads(int cores) const {
  return cpu_threads == 0 ? std::clamp(cores, 1, 4)
                          : std::clamp(cpu_threads, 1, std::max(cores, 1));
}

Tuning Tuning::Clamped() const {
  Tuning t = *this;
  t.max_load = std::clamp(max_load, 20, 95);
  t.overlap_ms = std::clamp(overlap_ms, 250, kMaxOverlapMs);
  t.ahead = std::clamp(ahead, 1, 6);
  t.cpu_threads = std::clamp(cpu_threads, 0, 16);
  t.cleanup = std::clamp(cleanup, 0, 100);
  return t;
}

Tuning Tuning::Fitted(int64_t window_ms) const {
  Tuning t = *this;
  const int64_t load = window_ms * 100 / 4921;
  t.hold = load <= 95;
  Tuning best = t;
  best.overlap_ms = kMaxOverlapMs;
  best.ahead = 2;
  // Twice the time, as the GPU counts, so the longest blend never costs the
  // better model its place.
  if (2 * window_ms <= best.BudgetMs()) return best;
  if (load <= 25) {
    t.overlap_ms = 1000;
    t.ahead = 1;
  } else if (load <= 60) {
    t.overlap_ms = 1000;
    t.ahead = 2;
  } else if (load <= 95) {
    t.overlap_ms = 500;
    t.ahead = 4;
  } else {
    t.overlap_ms = 250;
    t.ahead = 1;
  }
  return t;
}

std::vector<Backend> Candidates(Processor processor,
                                const std::vector<Backend>& available) {
  std::vector<Backend> result;
  for (const Backend backend : {Backend::kNpu, Backend::kGpu}) {
    if (std::find(available.begin(), available.end(), backend) ==
        available.end()) {
      continue;
    }
    if (processor == Processor::kAuto ||
        (processor == Processor::kGpu && backend == Backend::kGpu) ||
        (processor == Processor::kNpu && backend == Backend::kNpu)) {
      result.push_back(backend);
    }
  }
  return result;
}

std::optional<BestBackend> ChooseBackend(const Times& times,
                                         Processor processor,
                                         const std::vector<Backend>& available) {
  const auto candidates = Candidates(processor, available);
  bool complete = true;
  std::optional<Measurement> fastest;
  for (const Backend backend : candidates) {
    const auto found = times.find(backend);
    if (found == times.end()) {
      complete = false;
      continue;
    }
    if (found->second < 0) continue;
    const Measurement m{backend, found->second};
    if (!fastest || m.Cost() < fastest->Cost()) fastest = m;
  }
  const auto cpu = times.find(Backend::kCpu);
  if (processor == Processor::kGpu || processor == Processor::kNpu) {
    if (fastest) return BestBackend{*fastest, complete};
    if (complete && cpu != times.end()) {
      return BestBackend{{Backend::kCpu, cpu->second}, true};
    }
    return std::nullopt;
  }
  if (cpu == times.end()) {
    if (fastest) return BestBackend{*fastest, false};
    return std::nullopt;
  }
  if (fastest && fastest->wall_ms * 4 < cpu->second * 3) {
    return BestBackend{*fastest, complete};
  }
  return BestBackend{{Backend::kCpu, cpu->second}, complete};
}

Plan PlanModel(const Tuning& tuning, const std::map<const ModelKind*, Times>& times,
               const std::vector<Backend>& available) {
  std::vector<const ModelKind*> kinds;
  if (tuning.model) {
    kinds = {tuning.model};
  } else {
    kinds = {&kQuality, &kLight};
  }
  Plan fastest;
  for (const ModelKind* kind : kinds) {
    const auto found = times.find(kind);
    const auto best = found == times.end()
                          ? std::nullopt
                          : ChooseBackend(found->second, tuning.processor, available);
    if (!best) return {kind, std::nullopt};
    if (best->measurement.Cost() <= tuning.BudgetMs()) {
      return {kind, best->measurement};
    }
    if (!best->complete) return {kind, std::nullopt};
    if (!fastest.use || best->measurement.Cost() < fastest.use->Cost()) {
      fastest = {kind, best->measurement};
    }
  }
  return fastest;
}

}  // namespace vocals
