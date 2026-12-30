// Tests without a model, a sound card or the network. The same rules are
// tested for Android in VocalSeparationDspTest.kt.
#include <cmath>
#include <cstdio>
#include <functional>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

#include "dsp.h"
#include "stream.h"
#include "tuning.h"

using namespace vocals;
using namespace std::chrono_literals;

namespace {

void Check(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error(what);
}

void Near(double expected, double actual, double tolerance, const std::string& what) {
  Check(std::abs(expected - actual) <= tolerance,
        what + ": expected " + std::to_string(expected) + ", got " +
            std::to_string(actual));
}

std::vector<float> Noise(int frames, unsigned seed = 7) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<float> values(-0.5f, 0.5f);
  std::vector<float> stereo(static_cast<size_t>(frames) * 2);
  for (float& value : stereo) value = values(random);
  return stereo;
}

double Level(const std::vector<float>& samples) {
  double sum = 0;
  for (const float sample : samples) sum += double(sample) * sample;
  return std::sqrt(sum / samples.size());
}

// A song in memory. The vocals are half of it, see Work.
class MemorySource : public PcmSource {
 public:
  explicit MemorySource(int frames, int rate = 1000) : rate_(rate) {
    samples = Noise(frames);
    available = frames;
  }
  int rate() const override { return rate_; }
  int64_t Available() const override { return available; }
  bool Ended() const override { return available * 2 == int64_t(samples.size()); }
  bool Read(int64_t frame, int count, float* stereo) override {
    std::copy_n(samples.data() + frame * 2, count * 2, stereo);
    return true;
  }
  std::vector<float> samples;
  std::atomic<int64_t> available;

 private:
  int rate_;
};

struct Player {
  explicit Player(int frames, int overlap_ms = 1000) {
    source = std::make_shared<MemorySource>(frames);
    stream = std::make_shared<WindowStream>(
        source, controls, overlap_ms, [] {}, [this] { ++late; });
  }
  // Separates one window.
  bool Work(float share = 0.5f) {
    Job job;
    if (stream->Urgency() < 0 || !stream->Take(job)) return false;
    windows.push_back(job.window);
    for (float& value : job.input) value *= share;
    std::vector<float> vocals = std::move(job.input);
    job.input.clear();
    // The model is wrong at the edges of a window.
    std::fill_n(vocals.begin(), 2 * edge, 0.0f);
    std::fill_n(vocals.end() - 2 * edge, 2 * edge, 0.0f);
    stream->Finish(job, std::move(vocals));
    return true;
  }
  std::vector<float> ReadAll(bool work) {
    std::vector<float> all, part(400);
    for (;;) {
      while (work && Work()) {
      }
      const int read = stream->Read(part.data(), 200);
      if (read <= 0) return all;
      all.insert(all.end(), part.begin(), part.begin() + read * 2);
    }
  }
  Controls controls;
  std::shared_ptr<MemorySource> source;
  std::shared_ptr<WindowStream> stream;
  std::atomic<int> late{0};
  std::vector<int64_t> windows;
  int edge = 0;
};

// The part after the fade from the original to the changed sound.
void CheckShare(const std::vector<float>& song, const std::vector<float>& heard,
                double share, size_t from, const std::string& what) {
  Check(heard.size() == song.size(), what + ": wrong length");
  for (size_t i = from; i < song.size(); ++i) {
    Near(song[i] * share, heard[i], 1e-4, what + " at " + std::to_string(i));
  }
}

const std::vector<std::pair<const char*, std::function<void()>>> kTests = {
    {"the forward transform matches a direct Fourier transform", [] {
       for (const ModelKind* kind : {&kQuality, &kLight}) {
         const int n = kind->fft_size;
         const auto input = Noise(kFrames);
         Spectrum spectrum(n, kind->bins);
         std::vector<float> tensor(spectrum.tensor_size());
         spectrum.Forward(input.data(), tensor.data());
         const int frame = 100;
         for (const int bin : {5, 77, kind->bins - 1}) {
           double re = 0, im = 0;
           for (int i = 0; i < n; ++i) {
             const int at = frame * kHop - n / 2 + i;
             const double w =
                 0.5 - 0.5 * std::cos(2 * std::numbers::pi * i / n);
             const double a = 2 * std::numbers::pi * bin * i / n;
             re += w * input[at * 2] * std::cos(a);
             im -= w * input[at * 2] * std::sin(a);
           }
           Near(re, tensor[size_t(bin) * kTimeSteps + frame], 0.02, "real part");
           Near(im, tensor[size_t(kind->bins + bin) * kTimeSteps + frame], 0.02,
                "imaginary part");
         }
       }
     }},
    {"the inverse restores the whole window", [] {
       for (const ModelKind* kind : {&kQuality, &kLight}) {
         const auto input = Noise(kFrames);
         Spectrum spectrum(kind->fft_size, kind->bins);
         std::vector<float> tensor(spectrum.tensor_size());
         std::vector<float> output(input.size());
         spectrum.Forward(input.data(), tensor.data());
         spectrum.Inverse(tensor.data(), output.data());
         for (size_t i = 0; i < input.size(); ++i) {
           Near(input[i], output[i], 1e-3, "sample " + std::to_string(i));
         }
       }
     }},
    {"unseen high notes are silent for a vocal model", [] {
       Spectrum spectrum(kLight.fft_size, kLight.bins);
       std::vector<float> input(size_t(kFrames) * 2), output(input.size());
       // 20 kHz is above the bins of the model.
       for (int i = 0; i < kFrames; ++i) {
         input[size_t(i) * 2] = input[size_t(i) * 2 + 1] = static_cast<float>(
             0.5 * std::sin(2 * std::numbers::pi * 20000 * i / kModelRate));
       }
       std::vector<float> tensor(spectrum.tensor_size());
       spectrum.Forward(input.data(), tensor.data());
       spectrum.Inverse(tensor.data(), output.data(), 1, false);
       Check(Level(output) < Level(input) * 0.01, "high notes are left");
       spectrum.Inverse(tensor.data(), output.data(), 1, true);
       Near(Level(input), Level(output), 1e-3, "kept high notes");
     }},
    {"the resampler keeps level and pitch", [] {
       for (const int rate : {48000, 96000, 22050}) {
         Resampler down(rate, kModelRate), up(kModelRate, rate);
         std::vector<float> input(size_t(rate) * 2), there(size_t(kModelRate) * 2),
             back(input.size());
         for (int i = 0; i < rate; ++i) {
           input[size_t(i) * 2] = input[size_t(i) * 2 + 1] = static_cast<float>(
               0.5 * std::sin(2 * std::numbers::pi * 1000 * i / rate));
         }
         down.Process(input, there);
         for (int i = 2000; i < kModelRate - 2000; ++i) {
           Near(0.5 * std::sin(2 * std::numbers::pi * 1000 * i / kModelRate),
                there[size_t(i) * 2], 0.002, std::to_string(rate) + " there");
         }
         up.Process(there, back);
         for (int i = 2000; i < rate - 2000; ++i) {
           Near(input[size_t(i) * 2], back[size_t(i) * 2], 0.004,
                std::to_string(rate) + " and back");
         }
       }
     }},
    {"the slider goes both ways", [] {
       Near(0.8, MixSample(0.8f, 0.5f, 0), 1e-6, "original");
       Near(0.3, MixSample(0.8f, 0.5f, -1), 1e-6, "no vocals");
       Near(0.55, MixSample(0.8f, 0.5f, -0.5f), 1e-6, "half the vocals");
       Near(0.5, MixSample(0.8f, 0.5f, 1), 1e-6, "only vocals");
       Near(0.65, MixSample(0.8f, 0.5f, 0.5f), 1e-6, "half the music");
     }},
    {"the cleanup removes leftovers and keeps the rest", [] {
       // Vocals with a trace of the music, and the other way round.
       std::vector<float> mix(400, 1.0f), little(400, 0.05f), most(400, 0.95f);
       CleanResidue(mix.data(), little.data(), little.size(), true, 1);
       CleanResidue(mix.data(), most.data(), most.size(), true, 1);
       Check(std::abs(little[0]) < 0.02, "a trace is left in the vocals");
       Check(most[0] > 0.9, "the vocals are damaged");
       std::vector<float> untouched(400, 0.05f);
       CleanResidue(mix.data(), untouched.data(), untouched.size(), true, 0);
       Near(0.05, untouched[0], 1e-6, "no cleanup");
     }},
    {"every overlap keeps the song whole", [] {
       for (const int overlap : {250, 500, 1000, 2000, kMaxOverlapMs}) {
         Player player(30000, overlap);
         player.controls.mix = -100;
         const auto heard = player.ReadAll(true);
         CheckShare(player.source->samples, heard, 0.5, 2000,
                    "overlap " + std::to_string(overlap));
       }
     }},
    {"the longest blend hides the edges of a window", [] {
       const int window = kWindowMs + 1;
       Player player(6 * window, kMaxOverlapMs);
       player.controls.mix = 100;
       player.edge = 100;
       const auto heard = player.ReadAll(true);
       const auto& song = player.source->samples;
       Check(heard.size() == song.size(), "wrong length");
       // The first window has no neighbour before it.
       for (size_t i = 2000; i < song.size() - 2 * window; ++i) {
         Near(song[i] * 0.5, heard[i], 0.01, "at " + std::to_string(i));
       }
     }},
    {"the original plays at zero without waiting", [] {
       Player player(20000);
       const auto heard = player.ReadAll(false);
       CheckShare(player.source->samples, heard, 1, 0, "original");
       Check(player.late == 0, "zero can not be late");
     }},
    {"a song plays to its end with many windows ahead", [] {
       Player player(60000);
       player.controls.mix = 100;
       player.controls.ahead = 5;
       const auto heard = player.ReadAll(true);
       CheckShare(player.source->samples, heard, 0.5, 2000, "ahead");
     }},
    {"playback waits for the vocals", [] {
       Player player(20000);
       player.controls.mix = -100;
       std::atomic<bool> read{false};
       std::vector<float> part(400);
       std::thread reader([&] {
         player.stream->Read(part.data(), 200);
         read = true;
       });
       std::this_thread::sleep_for(150ms);
       const bool early = read;
       while (!read) {
         if (!player.Work()) std::this_thread::sleep_for(1ms);
       }
       reader.join();
       Check(!early, "played before the vocals were there");
     }},
    {"playback does not wait when it should not", [] {
       Player player(20000);
       player.controls.mix = -100;
       player.controls.hold = false;
       // The start waits for a moment also then, a late window does not.
       while (player.Work()) {
       }
       std::vector<float> part(400);
       const auto begin = std::chrono::steady_clock::now();
       int read = 0;
       for (int i = 0; i < 90; ++i) read += player.stream->Read(part.data(), 200);
       Check(read > 17000, "the song stopped");
       Check(std::chrono::steady_clock::now() - begin < 1s, "the song waited");
     }},
    {"cancel ends a wait", [] {
       Player player(20000);
       player.controls.mix = -100;
       std::vector<float> part(400);
       int result = 0;
       std::thread reader([&] { result = player.stream->Read(part.data(), 200); });
       std::this_thread::sleep_for(50ms);
       player.stream->Cancel();
       reader.join();
       Check(result == -1, "cancel gives -1");
     }},
    {"a failed model lets the song go on", [] {
       Player player(20000);
       player.controls.mix = -100;
       player.controls.failed = true;
       const auto heard = player.ReadAll(false);
       CheckShare(player.source->samples, heard, 1, 0, "failed");
     }},
    {"a seek plays the right place", [] {
       Player player(40000);
       player.controls.mix = -100;
       std::vector<float> part(400);
       for (const int64_t target : {25000, 3000, 39900}) {
         player.stream->Seek(target);
         while (player.Work()) {
         }
         int64_t at = target;
         for (int i = 0; i < 5; ++i) {
           const int read = player.stream->Read(part.data(), 200);
           if (at >= 40000) {
             Check(read == 0, "no end after the seek");
             break;
           }
           for (int f = 0; f < read; ++f) {
             const double original = player.source->samples[size_t(at + f) * 2];
             const double heard = part[size_t(f) * 2];
             // Between the original and the part without vocals.
             Near(original * 0.75, heard, std::abs(original) * 0.25 + 1e-4, "seek");
           }
           at += read;
         }
       }
     }},
    {"a new revision is heard in windows not yet played", [] {
       Player player(40000);
       player.controls.mix = 100;
       player.controls.ahead = 3;
       while (player.Work()) {
       }
       ++player.controls.revision;
       while (player.Work(0.25f)) {
       }
       std::vector<float> all, part(400);
       for (int i = 0; i < 60; ++i) {
         while (player.Work(0.25f)) {
         }
         const int read = player.stream->Read(part.data(), 200);
         all.insert(all.end(), part.begin(), part.begin() + read * 2);
       }
       for (size_t i = 16000; i < all.size(); ++i) {
         Near(player.source->samples[i] * 0.25, all[i], 1e-4, "revision");
       }
     }},
    {"the decoder can be slower than the player", [] {
       Player player(30000);
       player.controls.mix = -100;
       player.source->available = 1000;
       std::atomic<bool> done{false};
       std::vector<float> heard;
       std::thread reader([&] {
         heard = player.ReadAll(false);
         done = true;
       });
       while (!done) {
         player.Work();
         if (player.source->available < 30000) player.source->available += 1000;
         std::this_thread::sleep_for(2ms);
       }
       reader.join();
       CheckShare(player.source->samples, heard, 0.5, 2000, "slow decoder");
     }},
    {"the settings are clamped", [] {
       Tuning t;
       t.max_load = 1000;
       t.overlap_ms = 1;
       t.ahead = 99;
       t.cpu_threads = -4;
       t.cleanup = 900;
       const Tuning c = t.Clamped();
       Check(c.max_load <= 100 && c.overlap_ms >= 100 && c.ahead < 20 &&
                 c.cpu_threads >= 0 && c.cleanup <= 100,
             "not clamped");
       Check(c == c.Clamped(), "clamped twice is different");
     }},
    {"the best model within the limit is chosen", [] {
       const std::vector<Backend> gpu{Backend::kGpu};
       const Tuning t;
       auto plan = PlanModel(t, {}, gpu);
       Check(plan.kind == &kQuality && !plan.use, "the better model comes first");
       plan = PlanModel(
           t, {{&kQuality, {{Backend::kGpu, 400}, {Backend::kCpu, 5000}}}}, gpu);
       Check(plan.kind == &kQuality && plan.use &&
                 plan.use->backend == Backend::kGpu,
             "a fast better model");
       const std::map<const ModelKind*, Times> slow{
           {&kQuality, {{Backend::kGpu, kRefused}, {Backend::kCpu, 5000}}}};
       plan = PlanModel(t, slow, gpu);
       Check(plan.kind == &kLight && !plan.use, "the lighter model is next");
       auto both = slow;
       both[&kLight] = {{Backend::kGpu, kRefused}, {Backend::kCpu, 1000}};
       plan = PlanModel(t, both, gpu);
       Check(plan.kind == &kLight && plan.use &&
                 plan.use->backend == Backend::kCpu,
             "the lighter model on the CPU");
       Tuning chosen;
       chosen.model = &kQuality;
       plan = PlanModel(chosen, both, gpu);
       Check(plan.kind == &kQuality && plan.use, "a chosen model is used anyway");
     }},
    {"the chosen processor is used", [] {
       const std::vector<Backend> gpu{Backend::kGpu};
       const Times times{{Backend::kGpu, 300}, {Backend::kCpu, 900}};
       const auto cpu = ChooseBackend(times, Processor::kCpu, gpu);
       Check(cpu && cpu->measurement.backend == Backend::kCpu, "CPU");
       const auto automatic = ChooseBackend(times, Processor::kAuto, gpu);
       Check(automatic && automatic->measurement.backend == Backend::kGpu, "auto");
       // A processor that can not run the model does not stop the song.
       const auto refused = ChooseBackend(
           {{Backend::kGpu, kRefused}, {Backend::kCpu, 900}}, Processor::kGpu, gpu);
       Check(refused && refused->measurement.backend == Backend::kCpu, "refused");
     }},
    {"the fitted settings follow the speed", [] {
       const Tuning t;
       const Tuning fast = t.Fitted(100), slow = t.Fitted(4000);
       Check(fast == fast.Clamped() && slow == slow.Clamped(), "not in range");
       Check(fast.ahead <= slow.ahead, "a slow computer needs more ahead");
       Check(fast.overlap_ms >= slow.overlap_ms, "a fast one can overlap more");
       Check(fast.overlap_ms == kMaxOverlapMs, "a fast one uses the best blend");
       for (int64_t ms = 50; ms < 6000; ms += 50) {
         const Tuning fitted = t.Fitted(ms);
         Check(fitted.overlap_ms < kMaxOverlapMs || 2 * ms <= fitted.BudgetMs(),
               "the best blend does not fit into the limit");
       }
     }},
};

}  // namespace

int main() {
  int failed = 0;
  for (const auto& [name, test] : kTests) {
    try {
      test();
      std::printf("ok    %s\n", name);
    } catch (const std::exception& error) {
      ++failed;
      std::printf("FAIL  %s\n      %s\n", name, error.what());
    }
    std::fflush(stdout);
  }
  std::printf("%zu tests, %d failed\n", kTests.size(), failed);
  return failed != 0;
}
