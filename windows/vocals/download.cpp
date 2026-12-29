#include <windows.h>
// After windows.h.
#include <bcrypt.h>
#include <winhttp.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string_view>

#include "model.h"

namespace vocals {
namespace {

constexpr wchar_t kFolder[] =
    L"https://github.com/TRvlvr/model_repo/releases/download/"
    L"all_public_uvr_models/";

struct CloseInternet {
  void operator()(void* handle) const { WinHttpCloseHandle(handle); }
};
using Internet = std::unique_ptr<void, CloseInternet>;

struct CloseFile {
  void operator()(void* handle) const { CloseHandle(handle); }
};
using File = std::unique_ptr<void, CloseFile>;

[[noreturn]] void Fail(const char* what) {
  throw std::runtime_error(std::string(what) + " (" +
                           std::to_string(GetLastError()) + ")");
}

bool EndsWith(std::wstring_view text, std::wstring_view end) {
  return text.size() >= end.size() &&
         text.substr(text.size() - end.size()) == end;
}

bool Allowed(std::wstring_view host) {
  return host == L"github.com" || host == L"huggingface.co" ||
         EndsWith(host, L".githubusercontent.com") || EndsWith(host, L".hf.co");
}

class Sha256 {
 public:
  Sha256() {
    if (BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash_, nullptr, 0, nullptr, 0,
                         0) < 0) {
      throw std::runtime_error("no SHA-256");
    }
  }
  ~Sha256() { BCryptDestroyHash(hash_); }
  void Add(const uint8_t* data, size_t size) {
    BCryptHashData(hash_, const_cast<PUCHAR>(data), static_cast<ULONG>(size), 0);
  }
  std::string Finish() {
    uint8_t digest[32];
    BCryptFinishHash(hash_, digest, sizeof(digest), 0);
    std::string text;
    for (const uint8_t byte : digest) {
      char hex[3];
      sprintf_s(hex, "%02x", byte);
      text += hex;
    }
    return text;
  }

 private:
  BCRYPT_HASH_HANDLE hash_ = nullptr;
};

struct Response {
  Internet connection, request;
};

// Follows redirects by hand, so that each host is checked.
Response Request(HINTERNET session, std::wstring url) {
  for (int hop = 0; hop < 6; ++hop) {
    URL_COMPONENTS parts{sizeof(parts)};
    parts.dwHostNameLength = parts.dwUrlPathLength = parts.dwExtraInfoLength =
        static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(url.c_str(), 0, 0, &parts)) Fail("bad address");
    const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
    if (parts.nScheme != INTERNET_SCHEME_HTTPS || !Allowed(host)) {
      throw std::runtime_error("the model moved to another site");
    }
    std::wstring path(parts.lpszUrlPath, parts.dwUrlPathLength);
    path.append(parts.lpszExtraInfo, parts.dwExtraInfoLength);
    Response response;
    response.connection.reset(
        WinHttpConnect(session, host.c_str(), parts.nPort, 0));
    if (!response.connection) Fail("no connection");
    response.request.reset(WinHttpOpenRequest(
        response.connection.get(), L"GET", path.c_str(), nullptr,
        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE));
    if (!response.request) Fail("no request");
    DWORD never = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    WinHttpSetOption(response.request.get(), WINHTTP_OPTION_REDIRECT_POLICY,
                     &never, sizeof(never));
    if (!WinHttpSendRequest(response.request.get(), nullptr, 0, nullptr, 0, 0, 0) ||
        !WinHttpReceiveResponse(response.request.get(), nullptr)) {
      Fail("no answer");
    }
    DWORD status = 0, size = sizeof(status);
    WinHttpQueryHeaders(response.request.get(),
                        WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        nullptr, &status, &size, nullptr);
    if (status == 200) return response;
    if (status < 300 || status >= 400) {
      throw std::runtime_error("HTTP " + std::to_string(status));
    }
    size = 0;
    WinHttpQueryHeaders(response.request.get(), WINHTTP_QUERY_LOCATION, nullptr,
                        nullptr, &size, nullptr);
    std::wstring location(size / sizeof(wchar_t) + 1, L'\0');
    if (!WinHttpQueryHeaders(response.request.get(), WINHTTP_QUERY_LOCATION,
                             nullptr, location.data(), &size, nullptr)) {
      Fail("bad redirect");
    }
    location.resize(size / sizeof(wchar_t));
    url = location;
  }
  throw std::runtime_error("too many redirects");
}

}  // namespace

bool ModelInstalled(const ModelKind& kind, const std::wstring& directory) {
  std::error_code error;
  const auto size = std::filesystem::file_size(
      std::filesystem::path(directory) / kind.file_name, error);
  return !error && size == static_cast<uintmax_t>(kind.bytes);
}

void FetchModel(const ModelKind& kind, const std::wstring& directory,
                const std::function<void(float)>& progress) {
  if (ModelInstalled(kind, directory)) return;
  const std::filesystem::path target =
      std::filesystem::path(directory) / kind.file_name;
  std::filesystem::path partial = target;
  partial += L".download";
  std::filesystem::create_directories(directory);

  progress(0);
  const Internet session(WinHttpOpen(
      L"Mornye", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
      WINHTTP_NO_PROXY_BYPASS, 0));
  if (!session) Fail("no network");
  WinHttpSetTimeouts(session.get(), 15000, 15000, 30000, 30000);
  const Response response =
      Request(session.get(), std::wstring(kFolder) + kind.file_name);

  std::error_code ignored;
  std::string digest;
  int64_t received = 0;
  try {
    HANDLE created = CreateFileW(partial.c_str(), GENERIC_WRITE, 0, nullptr,
                                 CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (created == INVALID_HANDLE_VALUE) Fail("cannot write the model");
    const File file(created);
    Sha256 hash;
    std::vector<uint8_t> buffer(1 << 16);
    for (;;) {
      DWORD count = 0, written = 0;
      if (!WinHttpReadData(response.request.get(), buffer.data(),
                           static_cast<DWORD>(buffer.size()), &count)) {
        Fail("the download stopped");
      }
      if (count == 0) break;
      received += count;
      if (received > kind.bytes) break;
      if (!WriteFile(file.get(), buffer.data(), count, &written, nullptr) ||
          written != count) {
        Fail("cannot write the model");
      }
      hash.Add(buffer.data(), count);
      progress(static_cast<float>(received) / kind.bytes);
    }
    digest = hash.Finish();
  } catch (...) {
    std::filesystem::remove(partial, ignored);
    throw;
  }
  if (received != kind.bytes || digest != kind.sha256) {
    std::filesystem::remove(partial, ignored);
    throw std::runtime_error("the downloaded model is damaged");
  }
  std::filesystem::rename(partial, target);
}

}  // namespace vocals
