#include "ffmpeg_source.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vocals {
namespace {

constexpr int64_t kSpareBytes = int64_t(1) << 30;

// Ends ffmpeg together with the app, however that ends.
HANDLE ChildJob() {
  static const HANDLE job = [] {
    const HANDLE created = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(created, JobObjectExtendedLimitInformation, &limits,
                            sizeof(limits));
    return created;
  }();
  return job;
}

std::wstring TemporaryPath() {
  static std::atomic<int> count{0};
  wchar_t folder[MAX_PATH + 1];
  const DWORD length = GetTempPathW(MAX_PATH + 1, folder);
  return std::wstring(folder, length) + L"mornye-vocals-" +
         std::to_wstring(GetCurrentProcessId()) + L"-" +
         std::to_wstring(++count) + L".pcm";
}

uint32_t U32(const uint8_t* p) {
  uint32_t value;
  std::memcpy(&value, p, 4);
  return value;
}

uint16_t U16(const uint8_t* p) {
  uint16_t value;
  std::memcpy(&value, p, 2);
  return value;
}

}  // namespace

std::wstring QuoteArgument(const std::wstring& argument) {
  std::wstring quoted = L"\"";
  size_t slashes = 0;
  for (const wchar_t c : argument) {
    if (c == L'\\') {
      ++slashes;
      continue;
    }
    quoted.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
    slashes = 0;
    quoted += c;
  }
  quoted.append(2 * slashes, L'\\');
  return quoted + L"\"";
}

FfmpegSource::FfmpegSource(const std::wstring& ffmpeg, const std::wstring& input,
                           const std::wstring& headers) {
  temporary_ = TemporaryPath();
  file_ = CreateFileW(temporary_.c_str(), GENERIC_READ | GENERIC_WRITE | DELETE,
                      FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, CREATE_ALWAYS,
                      FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                      nullptr);
  SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
  HANDLE output = nullptr, messages = nullptr;
  const HANDLE input_handle =
      CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                  &inherit, OPEN_EXISTING, 0, nullptr);
  if (file_ == INVALID_HANDLE_VALUE ||
      !CreatePipe(&output_, &output, &inherit, 1 << 20) ||
      !CreatePipe(&messages_, &messages, &inherit, 0)) {
    status_ = SourceStatus::kFailed;
  } else {
    SetHandleInformation(output_, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(messages_, HANDLE_FLAG_INHERIT, 0);
    std::wstring command = QuoteArgument(ffmpeg) +
                           L" -hide_banner -nostdin -nostats -loglevel info";
    if (!headers.empty()) command += L" -headers " + QuoteArgument(headers);
    command += L" -i " + QuoteArgument(input) +
               L" -map 0:a:0 -vn -sn -dn -map_metadata -1 -f wav"
               L" -c:a pcm_f32le pipe:1";

    // Only these three handles go to ffmpeg, not whatever else is inheritable.
    HANDLE handles[] = {input_handle, output, messages};
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<uint8_t> storage(size);
    STARTUPINFOEXW startup{};
    startup.lpAttributeList =
        reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &size);
    UpdateProcThreadAttribute(startup.lpAttributeList, 0,
                              PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles,
                              sizeof(handles), nullptr, nullptr);
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = input_handle;
    startup.StartupInfo.hStdOutput = output;
    startup.StartupInfo.hStdError = messages;
    PROCESS_INFORMATION process{};
    if (CreateProcessW(ffmpeg.c_str(), command.data(), nullptr, nullptr, TRUE,
                       CREATE_NO_WINDOW | CREATE_SUSPENDED |
                           EXTENDED_STARTUPINFO_PRESENT |
                           BELOW_NORMAL_PRIORITY_CLASS,
                       nullptr, nullptr, &startup.StartupInfo, &process)) {
      AssignProcessToJobObject(ChildJob(), process.hProcess);
      ResumeThread(process.hThread);
      CloseHandle(process.hThread);
      process_ = process.hProcess;
    } else {
      status_ = SourceStatus::kFailed;
    }
    DeleteProcThreadAttributeList(startup.lpAttributeList);
  }
  if (input_handle != INVALID_HANDLE_VALUE) CloseHandle(input_handle);
  if (output) CloseHandle(output);
  if (messages) CloseHandle(messages);
  if (!process_) return;
  listener_ = std::thread([this] { ReadMessages(); });
  decoder_ = std::thread([this] { Decode(); });
}

FfmpegSource::~FfmpegSource() {
  stopping_ = true;
  if (process_) TerminateProcess(process_, 1);
  if (decoder_.joinable()) decoder_.join();
  if (listener_.joinable()) listener_.join();
  for (const HANDLE handle : {process_, output_, messages_}) {
    if (handle) CloseHandle(handle);
  }
  if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
}

void FfmpegSource::ReadMessages() {
  std::string text;
  char buffer[4096];
  DWORD count = 0;
  while (ReadFile(messages_, buffer, sizeof(buffer), &count, nullptr) && count) {
    if (seconds_ >= 0 || text.size() > 1 << 20) continue;
    text.append(buffer, count);
    const size_t at = text.find("Duration: ");
    if (at == std::string::npos) continue;
    const size_t end = text.find(',', at);
    if (end == std::string::npos) continue;
    int hours = 0, minutes = 0;
    double seconds = 0;
    if (sscanf_s(text.c_str() + at + 10, "%d:%d:%lf", &hours, &minutes,
                 &seconds) == 3) {
      seconds_ = hours * 3600.0 + minutes * 60.0 + seconds;
    }
  }
  silent_ = true;
}

bool FfmpegSource::ParseHeader(std::vector<uint8_t>& data) {
  if (data.size() < 12) return false;
  size_t at = 12;
  while (at + 8 <= data.size()) {
    const uint32_t size = U32(&data[at + 4]);
    if (std::memcmp(&data[at], "data", 4) == 0) {
      data.erase(data.begin(), data.begin() + at + 8);
      return channels_ > 0;
    }
    if (at + 8 + size > data.size()) return false;
    if (std::memcmp(&data[at], "fmt ", 4) == 0) {
      channels_ = U16(&data[at + 10]);
      rate_ = static_cast<int>(U32(&data[at + 12]));
    }
    at += 8 + size + (size & 1);
  }
  return false;
}

bool FfmpegSource::RoomFor(double seconds) const {
  ULARGE_INTEGER available{};
  const std::wstring folder = temporary_.substr(0, temporary_.rfind(L'\\') + 1);
  if (!GetDiskFreeSpaceExW(folder.c_str(), &available, nullptr, nullptr)) {
    return true;
  }
  return static_cast<double>(available.QuadPart) >
         std::max(seconds, 0.0) * rate_ * 8 + kSpareBytes;
}

bool FfmpegSource::Append(const uint8_t* data, size_t size) {
  rest_.insert(rest_.end(), data, data + size);
  const size_t frame_bytes = static_cast<size_t>(channels_) * 4;
  const size_t frames = rest_.size() / frame_bytes;
  if (frames == 0) return true;
  const void* bytes = rest_.data();
  if (channels_ == 1) {
    mono_.resize(frames * 2);
    for (size_t i = 0; i < frames; ++i) {
      std::memcpy(&mono_[2 * i], &rest_[4 * i], 4);
      mono_[2 * i + 1] = mono_[2 * i];
    }
    bytes = mono_.data();
  }
  OVERLAPPED at{};
  ULARGE_INTEGER offset;
  offset.QuadPart = static_cast<ULONGLONG>(available_.load()) * 8;
  at.Offset = offset.LowPart;
  at.OffsetHigh = offset.HighPart;
  DWORD written = 0;
  if (!WriteFile(file_, bytes, static_cast<DWORD>(frames * 8), &written, &at) ||
      written != frames * 8) {
    return false;
  }
  rest_.erase(rest_.begin(), rest_.begin() + frames * frame_bytes);
  available_ += static_cast<int64_t>(frames);
  return true;
}

void FfmpegSource::Decode() {
  std::vector<uint8_t> buffer(1 << 18), header;
  bool parsed = false;
  DWORD count = 0;
  while (!stopping_ && ReadFile(output_, buffer.data(),
                                static_cast<DWORD>(buffer.size()), &count,
                                nullptr)) {
    if (count == 0) continue;
    const uint8_t* data = buffer.data();
    size_t size = count;
    if (!parsed) {
      header.insert(header.end(), data, data + size);
      if (!ParseHeader(header)) {
        if (header.size() > 1 << 20) break;
        continue;
      }
      parsed = true;
      data = header.data();
      size = header.size();
      // The length is printed before the first samples, on the other pipe.
      for (int i = 0; i < 50 && seconds_ < 0 && !silent_; ++i) Sleep(2);
      if (channels_ > 2 || rate_ < 8000 || rate_ > 384000 ||
          !RoomFor(seconds_)) {
        status_ = SourceStatus::kUnsupported;
        TerminateProcess(process_, 1);
        return;
      }
    }
    if (size && !Append(data, size)) break;
    if (status_ == SourceStatus::kOpening && available_ > 0) {
      status_ = SourceStatus::kReady;
    }
  }
  ended_ = true;
  if (status_ == SourceStatus::kOpening) status_ = SourceStatus::kFailed;
}

int64_t FfmpegSource::DeclaredFrames() const {
  if (ended_) return available_;
  if (seconds_ <= 0) return -1;
  return std::max<int64_t>(
      static_cast<int64_t>(std::ceil((seconds_ + 0.1) * rate_)), available_);
}

bool FfmpegSource::Read(int64_t frame, int count, float* stereo) {
  OVERLAPPED at{};
  ULARGE_INTEGER offset;
  offset.QuadPart = static_cast<ULONGLONG>(frame) * 8;
  at.Offset = offset.LowPart;
  at.OffsetHigh = offset.HighPart;
  const DWORD bytes = static_cast<DWORD>(count) * 8;
  DWORD read = 0;
  return ReadFile(file_, stereo, bytes, &read, &at) && read == bytes;
}

}  // namespace vocals
