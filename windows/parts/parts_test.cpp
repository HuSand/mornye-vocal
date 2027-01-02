// Checks what works on every computer, also one without a graphics card.
#include "parts.h"

#include <cstdio>

int main() {
  int failed = 0;
  const auto expect = [&failed](bool right, const char* what) {
    std::printf("%s %s\n", right ? "ok  " : "FAIL", what);
    failed += !right;
  };
  char name[256];
  for (int i = 0; i < kPartsProcessors; ++i) {
    if (mornye_parts_name(i, name, sizeof(name))) std::printf("%s\n", name);
    expect(!mornye_parts_name(i, name, 1), "a name that does not fit");
    expect(!mornye_parts_open(i, L"missing.onnx"), "a missing graph");
  }
  expect(!mornye_parts_name(kPartsProcessors, name, sizeof(name)),
         "an unknown processor");
  expect(!mornye_parts_open(kPartsProcessors, L"missing.onnx"),
         "a graph on an unknown processor");
  expect(!mornye_parts_run(nullptr, nullptr, nullptr, nullptr, nullptr),
         "no session");
  mornye_parts_close(nullptr);
  return failed != 0;
}
