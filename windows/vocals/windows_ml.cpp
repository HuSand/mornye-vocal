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

#include "model.h"

// Runs the models with the machine learning runtime of Windows itself, so the
// app ships none.
namespace vocals {
namespace {

using namespace winrt::Windows::AI::MachineLearning;
using winrt::check_hresult;
using winrt::com_ptr;

std::runtime_error Failure(const winrt::hresult_error& error) {
  char code[16];
  sprintf_s(code, "0x%08x", static_cast<unsigned>(error.code().value));
  return std::runtime_error(std::string(code) + " " +
                            winrt::to_string(error.message()));
}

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

LearningModelDevice DeviceFor(Backend backend) {
  if (backend == Backend::kCpu) {
    return LearningModelDevice(LearningModelDeviceKind::Cpu);
  }
  if (backend == Backend::kGpu) {
    const auto adapter = FindGpu();
    if (!adapter) throw std::runtime_error("no graphics card");
    return DeviceOn(adapter.get(), D3D_FEATURE_LEVEL_11_0);
  }
  const auto adapter = FindNpu();
  if (!adapter) throw std::runtime_error("no NPU");
  return DeviceOn(adapter.get(), D3D_FEATURE_LEVEL_1_0_CORE);
}

class WindowsMlSession : public Session {
 public:
  WindowsMlSession(const std::wstring& path, const ModelKind& kind,
                   Backend backend, int threads)
      : shape_{1, 4, kind.bins, kTimeSteps} {
    const auto model = LearningModel::LoadFromFilePath(path);
    input_ = model.InputFeatures().GetAt(0).Name();
    output_ = model.OutputFeatures().GetAt(0).Name();
    LearningModelSessionOptions options;
    options.BatchSizeOverride(1);
    options.CloseModelOnSessionCreation(true);
    if (backend == Backend::kCpu) {
      check_hresult(options.as<ILearningModelSessionOptionsNative>()
                        ->SetIntraOpNumThreadsOverride(threads));
      // Threads that wait for work would keep the cores busy between windows.
      if (const auto more =
              options.try_as<ILearningModelSessionOptionsNative1>()) {
        more->SetIntraOpThreadSpinning(FALSE);
      }
    }
    session_ = LearningModelSession(model, DeviceFor(backend), options);
  }

  void Run(std::vector<float>& tensor) override try {
    LearningModelBinding binding(session_);
    binding.Bind(input_, TensorFloat::CreateFromArray(shape_, tensor));
    const auto result = session_.Evaluate(binding, L"");
    if (!result.Succeeded()) throw std::runtime_error("the model failed");
    const auto reference =
        result.Outputs().Lookup(output_).as<TensorFloat>().CreateReference();
    BYTE* data = nullptr;
    UINT32 size = 0;
    check_hresult(
        reference.as<::Windows::Foundation::IMemoryBufferByteAccess>()->GetBuffer(
            &data, &size));
    if (size != tensor.size() * sizeof(float)) {
      throw std::runtime_error("the model gave another size");
    }
    std::memcpy(tensor.data(), data, size);
  } catch (const winrt::hresult_error& error) {
    throw Failure(error);
  }

 private:
  const std::vector<int64_t> shape_;
  winrt::hstring input_, output_;
  LearningModelSession session_{nullptr};
};

}  // namespace

std::vector<Backend> FindAccelerators() {
  std::vector<Backend> found;
  if (FindNpu()) found.push_back(Backend::kNpu);
  if (FindGpu()) found.push_back(Backend::kGpu);
  return found;
}

std::string DescribeRuntime() {
  wchar_t build[32] = L"";
  DWORD size = sizeof(build);
  RegGetValueW(HKEY_LOCAL_MACHINE,
               L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion",
               L"CurrentBuildNumber", RRF_RT_REG_SZ, nullptr, build, &size);
  std::string text = "windows " + winrt::to_string(build);
  if (const auto gpu = FindGpu()) {
    DXGI_ADAPTER_DESC1 description{};
    gpu->GetDesc1(&description);
    LARGE_INTEGER driver{};
    gpu->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver);
    char id[80];
    sprintf_s(id, ", gpu %04x:%04x driver %llx", description.VendorId,
              description.DeviceId, static_cast<uint64_t>(driver.QuadPart));
    text += id;
  }
  if (const auto npu = FindNpu()) {
    uint64_t driver = 0;
    npu->GetProperty(DXCoreAdapterProperty::DriverVersion, sizeof(driver),
                     &driver);
    char id[48];
    sprintf_s(id, ", npu driver %llx", driver);
    text += id;
  }
  return text;
}

std::unique_ptr<Session> OpenSession(const std::wstring& path,
                                     const ModelKind& kind, Backend backend,
                                     int threads) try {
  return std::make_unique<WindowsMlSession>(path, kind, backend, threads);
} catch (const winrt::hresult_error& error) {
  throw Failure(error);
}

}  // namespace vocals
