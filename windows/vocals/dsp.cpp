#include "dsp.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace vocals {
namespace {

constexpr int kSilentBins = 3;
constexpr double kPi = std::numbers::pi;

double Blackman(double x) {
  if (std::abs(x) >= 1) return 0;
  const double t = (x + 1) / 2;
  return 0.42 - 0.5 * std::cos(2 * kPi * t) + 0.08 * std::cos(4 * kPi * t);
}

double Sinc(double x) {
  return std::abs(x) < 1e-9 ? 1.0 : std::sin(kPi * x) / (kPi * x);
}

}  // namespace

Spectrum::Spectrum(int fft_size, int bins)
    : size_(fft_size),
      bins_(bins),
      radix2_(fft_size & -fft_size),
      radix_(fft_size / radix2_),
      cos_(fft_size),
      sin_(fft_size),
      window_(fft_size),
      envelope_(kFrames),
      re_(fft_size),
      im_(fft_size),
      sub_re_(fft_size),
      sub_im_(fft_size),
      reversed_(radix2_) {
  for (int i = 0; i < size_; ++i) {
    const double angle = 2 * kPi * i / size_;
    cos_[i] = static_cast<float>(std::cos(angle));
    sin_[i] = static_cast<float>(std::sin(angle));
    window_[i] = static_cast<float>(0.5 - 0.5 * std::cos(angle));
  }
  for (int i = 1, j = 0; i < radix2_; ++i) {
    int bit = radix2_ >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    reversed_[i] = j;
  }
  std::vector<double> weight(kFrames);
  for (int frame = 0; frame < kTimeSteps; ++frame) {
    const int start = frame * kHop - size_ / 2;
    for (int i = 0; i < size_; ++i) {
      const int p = start + i;
      if (p >= 0 && p < kFrames) weight[p] += double(window_[i]) * window_[i];
    }
  }
  for (int i = 0; i < kFrames; ++i) {
    envelope_[i] = static_cast<float>(1 / (size_ * weight[i]));
  }
  for (int bin = 0; bin < kSilentBins; ++bin) {
    outside_.push_back(bin);
    if (bin) outside_.push_back(size_ - bin);
  }
  for (int bin = bins_; bin <= size_ - bins_; ++bin) outside_.push_back(bin);
  outside_re_.resize(outside_.size() * kTimeSteps);
  outside_im_.resize(outside_.size() * kTimeSteps);
}

void Spectrum::Transform() {
  // One power-of-two transform per remainder, then a direct sum over those.
  for (int r = 0; r < radix_; ++r) {
    float* re = &sub_re_[static_cast<size_t>(r) * radix2_];
    float* im = &sub_im_[static_cast<size_t>(r) * radix2_];
    for (int m = 0; m < radix2_; ++m) {
      re[reversed_[m]] = re_[radix_ * m + r];
      im[reversed_[m]] = im_[radix_ * m + r];
    }
    for (int length = 2; length <= radix2_; length <<= 1) {
      const int half = length / 2;
      const int stride = size_ / length;
      for (int start = 0; start < radix2_; start += length) {
        for (int k = 0; k < half; ++k) {
          const float c = cos_[k * stride], s = sin_[k * stride];
          const int a = start + k, b = a + half;
          const float tr = re[b] * c + im[b] * s;
          const float ti = im[b] * c - re[b] * s;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
  }
  for (int k = 0; k < size_; ++k) {
    const int m = k & (radix2_ - 1);
    float re = sub_re_[m], im = sub_im_[m];
    int twiddle = 0;
    for (int r = 1; r < radix_; ++r) {
      twiddle += k;
      if (twiddle >= size_) twiddle -= size_;
      const float c = cos_[twiddle], s = sin_[twiddle];
      const float x = sub_re_[static_cast<size_t>(r) * radix2_ + m];
      const float y = sub_im_[static_cast<size_t>(r) * radix2_ + m];
      re += x * c + y * s;
      im += y * c - x * s;
    }
    re_[k] = re;
    im_[k] = im;
  }
}

void Spectrum::Forward(const float* stereo, float* tensor) {
  const size_t plane = static_cast<size_t>(bins_) * kTimeSteps;
  for (int frame = 0; frame < kTimeSteps; ++frame) {
    const int start = frame * kHop - size_ / 2;
    for (int i = 0; i < size_; ++i) {
      int p = start + i;
      if (p < 0) p = -p;
      if (p >= kFrames) p = 2 * kFrames - 2 - p;
      re_[i] = stereo[2 * p] * window_[i];
      im_[i] = stereo[2 * p + 1] * window_[i];
    }
    Transform();
    const size_t kept = frame * outside_.size();
    for (size_t slot = 0; slot < outside_.size(); ++slot) {
      outside_re_[kept + slot] = re_[outside_[slot]];
      outside_im_[kept + slot] = im_[outside_[slot]];
    }
    for (int bin = 0; bin < bins_; ++bin) {
      const size_t index = static_cast<size_t>(bin) * kTimeSteps + frame;
      if (bin < kSilentBins) {
        for (int part = 0; part < 4; ++part) tensor[part * plane + index] = 0;
        continue;
      }
      const int mirror = size_ - bin;
      tensor[index] = 0.5f * (re_[bin] + re_[mirror]);
      tensor[plane + index] = 0.5f * (im_[bin] - im_[mirror]);
      tensor[2 * plane + index] = 0.5f * (im_[bin] + im_[mirror]);
      tensor[3 * plane + index] = 0.5f * (re_[mirror] - re_[bin]);
    }
  }
}

void Spectrum::Inverse(const float* tensor, float* stereo, float gain,
                       bool keep_outside) {
  const size_t plane = static_cast<size_t>(bins_) * kTimeSteps;
  std::fill(stereo, stereo + 2 * static_cast<size_t>(kFrames), 0.0f);
  for (int frame = 0; frame < kTimeSteps; ++frame) {
    for (int bin = 0; bin < bins_; ++bin) {
      const size_t index = static_cast<size_t>(bin) * kTimeSteps + frame;
      const float lr = gain * tensor[index];
      const float li = gain * tensor[plane + index];
      const float rr = gain * tensor[2 * plane + index];
      const float ri = gain * tensor[3 * plane + index];
      re_[bin] = lr - ri;
      im_[bin] = li + rr;
      if (bin) {
        re_[size_ - bin] = lr + ri;
        im_[size_ - bin] = rr - li;
      }
    }
    const size_t kept = frame * outside_.size();
    for (size_t slot = 0; slot < outside_.size(); ++slot) {
      re_[outside_[slot]] = keep_outside ? outside_re_[kept + slot] : 0;
      im_[outside_[slot]] = keep_outside ? outside_im_[kept + slot] : 0;
    }
    for (int i = 0; i < size_; ++i) im_[i] = -im_[i];
    Transform();
    const int start = frame * kHop - size_ / 2;
    const int from = std::max(0, -start);
    const int to = std::min(size_, kFrames - start);
    for (int i = from; i < to; ++i) {
      stereo[2 * (start + i)] += re_[i] * window_[i];
      stereo[2 * (start + i) + 1] -= im_[i] * window_[i];
    }
  }
  for (int i = 0; i < kFrames; ++i) {
    stereo[2 * i] *= envelope_[i];
    stereo[2 * i + 1] *= envelope_[i];
  }
}

void CleanResidue(const float* mixture, float* vocals, size_t tensor_size,
                  bool keep_vocals, float amount) {
  const size_t plane = tensor_size / 4;
  for (int channel = 0; channel < 2; ++channel) {
    const size_t re = 2 * channel * plane, im = re + plane;
    for (size_t i = 0; i < plane; ++i) {
      const float vr = vocals[re + i], vi = vocals[im + i];
      const float br = mixture[re + i] - vr, bi = mixture[im + i] - vi;
      const float vocal_power = vr * vr + vi * vi;
      const float backing_power = br * br + bi * bi;
      const float kept = keep_vocals ? vocal_power : backing_power;
      const float removed = keep_vocals ? backing_power : vocal_power;
      const float mask = kept <= 0 ? 1.0f : kept / (kept + amount * removed);
      vocals[re + i] = keep_vocals ? vr * mask : vr + br * (1 - mask);
      vocals[im + i] = keep_vocals ? vi * mask : vi + bi * (1 - mask);
    }
  }
}

Resampler::Resampler(int source_rate, int target_rate) {
  const int divisor = std::gcd(source_rate, target_rate);
  phases_ = target_rate / divisor;
  source_step_ = source_rate / divisor;
  const double bandwidth =
      std::min(1.0, double(target_rate) / source_rate) * 0.92;
  radius_ = static_cast<int>(std::ceil(24 / bandwidth));
  if (source_rate == target_rate) return;
  const int taps = 2 * radius_;
  coefficients_.resize(static_cast<size_t>(phases_) * taps);
  std::vector<double> row(taps);
  for (int phase = 0; phase < phases_; ++phase) {
    double sum = 0;
    for (int tap = 0; tap < taps; ++tap) {
      const double distance = (tap - radius_ + 1) - double(phase) / phases_;
      row[tap] = Sinc(distance * bandwidth) * bandwidth *
                 Blackman(distance / (radius_ + 1));
      sum += row[tap];
    }
    for (int tap = 0; tap < taps; ++tap) {
      coefficients_[static_cast<size_t>(phase) * taps + tap] =
          static_cast<float>(row[tap] / sum);
    }
  }
}

void Resampler::Process(const std::vector<float>& input,
                        std::vector<float>& output) const {
  if (coefficients_.empty()) {
    const size_t shared = std::min(input.size(), output.size());
    std::copy_n(input.begin(), shared, output.begin());
    std::fill(output.begin() + shared, output.end(), 0.0f);
    return;
  }
  const int64_t frames = static_cast<int64_t>(input.size() / 2);
  const int taps = 2 * radius_;
  for (size_t frame = 0; frame < output.size() / 2; ++frame) {
    const int64_t scaled = static_cast<int64_t>(frame) * source_step_;
    const int64_t first = scaled / phases_ - radius_ + 1;
    const float* row = &coefficients_[(scaled % phases_) * taps];
    float left = 0, right = 0;
    if (first >= 0 && first + taps <= frames) {
      const float* in = &input[2 * first];
      for (int tap = 0; tap < taps; ++tap) {
        left += row[tap] * in[2 * tap];
        right += row[tap] * in[2 * tap + 1];
      }
    } else {
      for (int tap = 0; tap < taps; ++tap) {
        const int64_t at = std::clamp<int64_t>(first + tap, 0, frames - 1);
        left += row[tap] * input[2 * at];
        right += row[tap] * input[2 * at + 1];
      }
    }
    output[2 * frame] = left;
    output[2 * frame + 1] = right;
  }
}

}  // namespace vocals
