#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// The processors, the most frugal one first.
enum { kPartsNpu = 0, kPartsGpu = 1, kPartsProcessors = 2 };

// Writes the name of a processor with the version of its driver to `name`.
// Returns 0 when this computer has none or `size` is too small.
__declspec(dllexport) int mornye_parts_name(int processor, char* name, int size);

// Opens the ONNX graph at the path `graph`, which takes a while. Returns null
// when that fails.
__declspec(dllexport) void* mornye_parts_open(int processor,
                                              const wchar_t* graph);

// Runs the graph once. `spectrum` of 1 x 4 x 2048 x 336 and `sound` of
// 1 x 2 x 1 x 343980 go in, `spectrum_out` of 1 x 16 x 2048 x 336 and
// `sound_out` of 1 x 8 x 1 x 343980 are filled. Returns 0 when that fails.
__declspec(dllexport) int mornye_parts_run(void* session, const float* spectrum,
                                           const float* sound,
                                           float* spectrum_out,
                                           float* sound_out);

__declspec(dllexport) void mornye_parts_close(void* session);

#ifdef __cplusplus
}
#endif
