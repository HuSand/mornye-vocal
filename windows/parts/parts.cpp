// clang-format off
#include <windows.h>
#include <unknwn.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.AI.MachineLearning.h>
#include <memorybuffer.h>
#include <d3d12.h>
#include <dxcore.h>
#include <dxgi1_6.h>
#include <windows.ai.machinelearning.native.h>
// clang-format on

#include <cstring>
#include <stdexcept>
#include <string>

#include "parts.h"

// Uses the machine learning runtime of Windows itself, so the app ships none.
namespace {

using namespace winrt::Windows::AI::MachineLearning;
using winrt::check_hresult;
using winrt::com_ptr;

constexpr uint32_t kBins = 2048, kFrames = 336, kSamples = 343980;

// The fastest graphics card, never the software one.
com_ptr<IDXGIAdapter1> FindGpu() {
  com_ptr<IDXGIFactory6> factory;
  if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(factory.put())))) return nullptr;
  for (UINT i = 0;; ++i) {
    com_ptr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapterByGpuPreference(
            i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            IID_PPV_ARGS(adapter.put())))) {
      return nullptr;
    }
    DXGI_ADAPTER_DESC1 description{};
    adapter->GetDesc1(&description);
    if (!(description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) return adapter;
  }
}

// The first device that computes but draws nothing. dxcore.dll is missing on
// old versions of Windows 10.
com_ptr<IDXCoreAdapter> FindNpu() {
  using Create = HRESULT(WINAPI*)(REFIID, void**);
  static const HMODULE library =
      LoadLibraryExW(L"dxcore.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!library) return nullptr;
  const auto create = reinterpret_cast<Create>(
      GetProcAddress(library, "DXCoreCreateAdapterFactory"));
  com_ptr<IDXCoreAdapterFactory> factory;
  if (!create || FAILED(create(IID_PPV_ARGS(factory.put())))) return nullptr;
  // DXCORE_ADAPTER_ATTRIBUTE_D3D12_GENERIC_ML, which older SDKs do not name.
  constexpr GUID kGenericMl = {
      0xb71b0d41, 0x1088, 0x422f, {0xa2, 0x7c, 0x02, 0x50, 0xb7, 0xd3, 0xa9, 0x88}};
  for (const GUID& attribute :
       {kGenericMl, DXCORE_ADAPTER_ATTRIBUTE_D3D12_CORE_COMPUTE}) {
    com_ptr<IDXCoreAdapterList> list;
    if (FAILED(factory->CreateAdapterList(1, &attribute,
                                          IID_PPV_ARGS(list.put())))) {
      continue;
    }
    for (uint32_t i = 0; i < list->GetAdapterCount(); ++i) {
      com_ptr<IDXCoreAdapter> adapter;
      if (FAILED(list->GetAdapter(i, IID_PPV_ARGS(adapter.put())))) continue;
      bool hardware = false;
      adapter->GetProperty(DXCoreAdapterProperty::IsHardware, sizeof(hardware),
                           &hardware);
      if (hardware &&
          !adapter->IsAttributeSupported(DXCORE_ADAPTER_ATTRIBUTE_D3D12_GRAPHICS)) {
        return adapter;
      }
    }
  }
  return nullptr;
}

LearningModelDevice DeviceOn(IUnknown* adapter, D3D_FEATURE_LEVEL level) {
  com_ptr<ID3D12Device> device;
  check_hresult(D3D12CreateDevice(adapter, level, IID_PPV_ARGS(device.put())));
  // A compute queue leaves the one that draws the window alone.
  D3D12_COMMAND_QUEUE_DESC description{};
  description.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  description.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
  com_ptr<ID3D12CommandQueue> queue;
  check_hresult(device->CreateCommandQueue(&description,
                                           IID_PPV_ARGS(queue.put())));
  const auto factory =
      winrt::get_activation_factory<LearningModelDevice,
                                    ILearningModelDeviceFactoryNative>();
  com_ptr<::IUnknown> created;
  check_hresult(factory->CreateFromD3D12CommandQueue(queue.get(), created.put()));
  return created.as<LearningModelDevice>();
}

LearningModelDevice DeviceFor(int processor) {
  if (processor == kPartsGpu) {
    if (const auto adapter = FindGpu()) {
      return DeviceOn(adapter.get(), D3D_FEATURE_LEVEL_11_0);
    }
  } else if (processor == kPartsNpu) {
    if (const auto adapter = FindNpu()) {
      return DeviceOn(adapter.get(), D3D_FEATURE_LEVEL_1_0_CORE);
    }
  }
  throw std::runtime_error("no such processor");
}

class Session {
 public:
  Session(int processor, const wchar_t* graph) {
    const auto device = DeviceFor(processor);
    LearningModelSessionOptions options;
    options.BatchSizeOverride(1);
    options.CloseModelOnSessionCreation(true);
    session_ = LearningModelSession(LearningModel::LoadFromFilePath(graph),
                                    device, options);
  }

  ~Session() { session_.Close(); }

  void Run(const float* spectrum, const float* sound, float* spectrum_out,
           float* sound_out) {
    LearningModelBinding binding(session_);
    binding.Bind(L"spectrum",
                 TensorFloat::CreateFromArray(
                     {1, 4, kBins, kFrames},
                     {spectrum, spectrum + 4 * kBins * kFrames}));
    binding.Bind(L"sound",
                 TensorFloat::CreateFromArray({1, 2, 1, kSamples},
                                              {sound, sound + 2 * kSamples}));
    const auto result = session_.Evaluate(binding, L"");
    if (!result.Succeeded()) throw std::runtime_error("the model failed");
    Read(result, L"spectrum_out", spectrum_out, 16 * kBins * kFrames);
    Read(result, L"sound_out", sound_out, 8 * kSamples);
  }

 private:
  static void Read(const LearningModelEvaluationResult& result,
                   const wchar_t* name, float* to, size_t count) {
    const auto reference =
        result.Outputs().Lookup(name).as<TensorFloat>().CreateReference();
    BYTE* data = nullptr;
    UINT32 size = 0;
    check_hresult(
        reference.as<::Windows::Foundation::IMemoryBufferByteAccess>()
            ->GetBuffer(&data, &size));
    if (size != count * sizeof(float)) {
      throw std::runtime_error("the model gave another size");
    }
    std::memcpy(to, data, size);
  }

  LearningModelSession session_{nullptr};
};

std::string NameOf(int processor) {
  char driver[32];
  std::string name;
  if (processor == kPartsGpu) {
    const auto gpu = FindGpu();
    if (!gpu) return {};
    DXGI_ADAPTER_DESC1 description{};
    gpu->GetDesc1(&description);
    LARGE_INTEGER version{};
    gpu->CheckInterfaceSupport(__uuidof(IDXGIDevice), &version);
    sprintf_s(driver, "%llx", static_cast<uint64_t>(version.QuadPart));
    name = "GPU " + winrt::to_string(description.Description);
  } else if (processor == kPartsNpu) {
    const auto npu = FindNpu();
    if (!npu) return {};
    char description[256] = "";
    npu->GetProperty(DXCoreAdapterProperty::DriverDescription,
                     sizeof(description) - 1, description);
    uint64_t version = 0;
    npu->GetProperty(DXCoreAdapterProperty::DriverVersion, sizeof(version),
                     &version);
    sprintf_s(driver, "%llx", version);
    name = std::string("NPU ") + description;
  } else {
    return {};
  }
  wchar_t build[32] = L"";
  DWORD size = sizeof(build);
  RegGetValueW(HKEY_LOCAL_MACHINE,
               L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion",
               L"CurrentBuildNumber", RRF_RT_REG_SZ, nullptr, build, &size);
  return name + ", driver " + driver + ", Windows " + winrt::to_string(build);
}

}  // namespace

int mornye_parts_name(int processor, char* name, int size) try {
  const auto text = NameOf(processor);
  if (text.empty() || static_cast<int>(text.size()) >= size) return 0;
  std::memcpy(name, text.c_str(), text.size() + 1);
  return 1;
} catch (...) {
  return 0;
}

void* mornye_parts_open(int processor, const wchar_t* graph) try {
  return new Session(processor, graph);
} catch (...) {
  return nullptr;
}

int mornye_parts_run(void* session, const float* spectrum, const float* sound,
                     float* spectrum_out, float* sound_out) try {
  if (!session) return 0;
  static_cast<Session*>(session)->Run(spectrum, sound, spectrum_out, sound_out);
  return 1;
} catch (...) {
  return 0;
}

void mornye_parts_close(void* session) try {
  delete static_cast<Session*>(session);
} catch (...) {
}
