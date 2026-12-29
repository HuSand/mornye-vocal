#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// The signal processing around the separation models. It mirrors
// VocalSpectrum.kt and VocalResampler.kt of the Android app, so both apps give
// a model the same input and use its output the same way.
namespace vocals {

constexpr int kHop = 1024;
constexpr int kTimeSteps = 256;
// Stereo frames in one window of the model: 5.9 s at 44.1 kHz.
constexpr int kFrames = (kTimeSteps - 1) * kHop;
constexpr int kModelRate = 44100;

// Windows of interleaved stereo to the model's spectrum and back. Both channels
// go through one complex transform.
class Spectrum {
 public:
  Spectrum(int fft_size, int bins);

  size_t tensor_size() const { return static_cast<size_t>(4) * bins_ * kTimeSteps; }
  int bins() const { return bins_; }

  // Writes the spectrum of kFrames stereo frames to tensor: left real, left
  // imaginary, right real, right imaginary, each bins x kTimeSteps.
  void Forward(const float* stereo, float* tensor);

  // The audio of tensor times gain. The bins no model sees (below 22 Hz and
  // above its range) come from the last Forward, or are silent.
  void Inverse(const float* tensor, float* stereo, float gain = 1.0f,
               bool keep_outside = true);

 private:
  void Transform();

  int size_;
  int bins_;
  int radix2_;
  int radix_;
  std::vector<float> cos_, sin_, window_, envelope_;
  std::vector<float> re_, im_, sub_re_, sub_im_;
  std::vector<int> reversed_;
  std::vector<int> outside_;
  std::vector<float> outside_re_, outside_im_;
};

// Weakens in vocals what belongs to the other part. Where the removed part is
// strong against the kept one, the quiet remains of it are taken out.
void CleanResidue(const float* mixture, float* vocals, size_t tensor_size,
                  bool keep_vocals, float amount);

// A windowed-sinc resampler for whole windows of interleaved stereo.
class Resampler {
 public:
  Resampler(int source_rate, int target_rate);
  void Process(const std::vector<float>& input, std::vector<float>& output) const;

 private:
  int phases_;
  int source_step_;
  int radius_;
  std::vector<float> coefficients_;
};

// level -1 is karaoke, 0 the original and 1 the vocals alone.
inline float MixSample(float input, float vocals, float level) {
  return level < 0 ? input + level * vocals : input + level * (vocals - input);
}

}  // namespace vocals
