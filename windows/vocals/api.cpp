// The C interface for Dart, and the "vocals://<song>" protocol for mpv.
#include <windows.h>

#include <algorithm>
#include <cstring>

#include "engine.h"

#define VOCALS_API extern "C" __declspec(dllexport)

namespace {

using vocals::Engine;
using vocals::SourceStatus;

// Never deleted: its threads run until the app ends.
std::atomic<Engine*> engine{nullptr};

std::wstring Wide(const char* text) {
  if (!text || !*text) return {};
  const int size = MultiByteToWideChar(CP_UTF8, 0, text, -1, nullptr, 0);
  std::wstring wide(static_cast<size_t>(size), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, text, -1, wide.data(), size);
  wide.resize(static_cast<size_t>(size) - 1);
  return wide;
}

// Copies as much as fits and gives the full length.
int CopyText(const std::string& text, char* out, int capacity) {
  if (out && capacity > 0) {
    const size_t count = std::min(text.size(), static_cast<size_t>(capacity) - 1);
    std::memcpy(out, text.data(), count);
    out[count] = 0;
  }
  return static_cast<int>(text.size());
}

constexpr int kFrameBytes = 2 * sizeof(float);

// The start of a stereo float WAV file. Without a length, which says to read to
// the end. mpv plays samples without a header too, but then adds up to an
// eighth of a second of noise to the end of a song.
struct WavHeader {
  explicit WavHeader(int rate) : rate(rate), bytes_per_second(rate * kFrameBytes) {}

  char riff[4] = {'R', 'I', 'F', 'F'};
  int32_t file_bytes = 0;
  char wave[4] = {'W', 'A', 'V', 'E'};
  char fmt[4] = {'f', 'm', 't', ' '};
  int32_t fmt_bytes = 16;
  int16_t format = 3;
  int16_t channels = 2;
  int32_t rate;
  int32_t bytes_per_second;
  int16_t frame_bytes = kFrameBytes;
  int16_t sample_bits = 32;
  char data[4] = {'d', 'a', 't', 'a'};
  int32_t data_bytes = 0;
};
static_assert(sizeof(WavHeader) == 44);
constexpr int64_t kHeaderBytes = sizeof(WavHeader);

// Bytes for mpv out of whole frames, behind the header.
class ByteStream {
 public:
  ByteStream(std::shared_ptr<vocals::WindowStream> stream, int64_t frames)
      : header_(stream->rate()),
        stream_(std::move(stream)),
        size_(kHeaderBytes + frames * kFrameBytes) {}

  int64_t Read(char* out, uint64_t count) {
    if (header_at_ < kHeaderBytes) {
      const int64_t length =
          std::min(static_cast<int64_t>(count), kHeaderBytes - header_at_);
      std::memcpy(out, reinterpret_cast<const char*>(&header_) + header_at_,
                  static_cast<size_t>(length));
      header_at_ += length;
      return length;
    }
    if (count == 0) return 0;
    if (skip_ > 0 || held_ > 0 || count < kFrameBytes) {
      if (held_ == 0) {
        const int read = stream_->Read(reinterpret_cast<float*>(rest_), 1);
        if (read <= 0) return read;
        held_ = kFrameBytes - skip_;
        skip_ = 0;
      }
      const int given = static_cast<int>(std::min<uint64_t>(count, held_));
      std::memcpy(out, rest_ + kFrameBytes - held_, given);
      held_ -= given;
      return given;
    }
    const int frames =
        static_cast<int>(std::min<uint64_t>(count / kFrameBytes, 8192));
    // mpv gives no promise about the alignment of its buffer.
    buffer_.resize(static_cast<size_t>(frames) * 2);
    const int read = stream_->Read(buffer_.data(), frames);
    if (read <= 0) return read;
    std::memcpy(out, buffer_.data(), static_cast<size_t>(read) * kFrameBytes);
    return static_cast<int64_t>(read) * kFrameBytes;
  }

  int64_t Seek(int64_t offset) {
    if (offset < 0 || offset > size_) return -1;
    held_ = 0;
    header_at_ = std::min(offset, kHeaderBytes);
    const int64_t audio = offset - header_at_;
    skip_ = static_cast<int>(audio % kFrameBytes);
    stream_->Seek(audio / kFrameBytes);
    return offset;
  }

  int64_t size() const { return size_; }
  void Cancel() { stream_->Cancel(); }

 private:
  const WavHeader header_;
  const std::shared_ptr<vocals::WindowStream> stream_;
  const int64_t size_;
  int64_t header_at_ = 0;
  std::vector<float> buffer_;
  alignas(float) char rest_[kFrameBytes];
  int held_ = 0;
  int skip_ = 0;
};

// From mpv/stream_cb.h.
struct MpvStreamInfo {
  void* cookie;
  int64_t (*read)(void* cookie, char* buffer, uint64_t count);
  int64_t (*seek)(void* cookie, int64_t offset);
  int64_t (*size)(void* cookie);
  void (*close)(void* cookie);
  void (*cancel)(void* cookie);
};
using MpvOpen = int (*)(void* user_data, char* uri, MpvStreamInfo* info);
using MpvAddProtocol = int (*)(void* mpv, const char* protocol, void* user_data,
                               MpvOpen open);
constexpr int kMpvLoadingFailed = -13;

ByteStream* Cookie(void* cookie) { return static_cast<ByteStream*>(cookie); }

int OpenForMpv(void*, char* uri, MpvStreamInfo* info) {
  Engine* current = engine;
  const char* id = std::strstr(uri, "://");
  if (!current || !id) return kMpvLoadingFailed;
  int64_t frames = 0;
  auto stream = current->Play(atoll(id + 3), frames);
  if (!stream) return kMpvLoadingFailed;
  info->cookie = new ByteStream(std::move(stream), frames);
  info->read = [](void* c, char* out, uint64_t n) { return Cookie(c)->Read(out, n); };
  info->seek = [](void* c, int64_t offset) { return Cookie(c)->Seek(offset); };
  info->size = [](void* c) { return Cookie(c)->size(); };
  info->close = [](void* c) { delete Cookie(c); };
  info->cancel = [](void* c) { Cookie(c)->Cancel(); };
  return 0;
}

}  // namespace

VOCALS_API void vocals_init(const char* directory) {
  if (!engine) engine = new Engine(Wide(directory));
}

VOCALS_API void vocals_set_ffmpeg(const char* path) {
  if (engine) engine.load()->SetFfmpeg(Wide(path));
}

VOCALS_API int64_t vocals_prepare() {
  return engine ? engine.load()->Prepare() : 0;
}

VOCALS_API int64_t vocals_measure() {
  return engine ? engine.load()->MeasureAgain() : 0;
}

VOCALS_API int vocals_finished(int64_t ticket) {
  return !engine || engine.load()->Finished(ticket);
}

VOCALS_API void vocals_set_mix(int mix) {
  if (engine) engine.load()->SetMix(mix);
}

// model: 0 automatic, 1 the better one, 2 the lighter one.
// processor: 0 automatic, 1 CPU, 2 GPU, 3 NPU.
VOCALS_API void vocals_set_tuning(int model, int processor, int max_load,
                                  int overlap_ms, int ahead, int hold,
                                  int cpu_threads, int cleanup) {
  if (!engine) return;
  vocals::Tuning t;
  t.model = model == 1   ? &vocals::kQuality
            : model == 2 ? &vocals::kLight
                         : nullptr;
  t.processor = static_cast<vocals::Processor>(std::clamp(processor, 0, 3));
  t.max_load = max_load;
  t.overlap_ms = overlap_ms;
  t.ahead = ahead;
  t.hold = hold != 0;
  t.cpu_threads = cpu_threads;
  t.cleanup = cleanup;
  engine.load()->SetTuning(t);
}

VOCALS_API int vocals_state(char* out, int capacity) {
  return CopyText(engine ? engine.load()->State() : "{}", out, capacity);
}

// Gives the lines since the last call. Capacity must hold 70000 bytes.
VOCALS_API int vocals_take_log(char* out, int capacity) {
  return CopyText(engine ? engine.load()->TakeLog() : "", out, capacity);
}

VOCALS_API int64_t vocals_open(const char* input, const char* headers) {
  return engine ? engine.load()->Open(Wide(input), Wide(headers)) : 0;
}

// 0 still opening, 1 ready, 2 not a stereo or mono song, 3 failed.
VOCALS_API int vocals_format(int64_t id, int* rate, int64_t* frames) {
  if (!engine) return 3;
  switch (engine.load()->Format(id, *rate, *frames)) {
    case SourceStatus::kOpening: return 0;
    case SourceStatus::kReady: return 1;
    case SourceStatus::kUnsupported: return 2;
    default: return 3;
  }
}

VOCALS_API void vocals_close(int64_t id) {
  if (engine) engine.load()->Close(id);
}

VOCALS_API void vocals_interrupt(int64_t id) {
  if (engine) engine.load()->Interrupt(id);
}

// Lets this mpv open "vocals://<song>". 0 when it worked.
VOCALS_API int vocals_register(void* mpv) {
  const HMODULE library = GetModuleHandleW(L"libmpv-2.dll");
  const auto add = library ? reinterpret_cast<MpvAddProtocol>(
                                 GetProcAddress(library, "mpv_stream_cb_add_ro"))
                           : nullptr;
  return add ? add(mpv, "vocals", nullptr, OpenForMpv) : kMpvLoadingFailed;
}
