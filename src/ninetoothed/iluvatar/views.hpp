#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <utility>

#include "iluvatar_kernels.hpp"
#include "tensor.h"

namespace infini::ops::iluvatar_nt {

using namespace ::ninetoothed::iluvatar;
using Kernel = void (*)(const View*, uint64_t, void*);

struct Arg {
  const void* data;

  std::array<int64_t, 6> sizes{};

  std::array<int64_t, 6> strides{};
};

inline int64_t dim(const Tensor& t, int axis) {
  return static_cast<int64_t>(t.size(axis));
}

inline int64_t count(const Tensor& t) {
  return static_cast<int64_t>(t.numel());
}

inline uint64_t div_up(uint64_t n, uint64_t d) { return (n + d - 1) / d; }

inline Arg flat(const Tensor& t) { return {t.data(), {count(t)}, {1}}; }

inline Arg matrix(const Tensor& t, int64_t m, int64_t n, int64_t pitch) {
  return {t.data(), {m, n}, {pitch, 1}};
}

inline bool is_aligned_16(const Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data()) % 16 == 0;
}

inline bool compatible(const Tensor& x, const Tensor& y) {
  return (x.dtype() == DataType::kBFloat16 ||
          x.dtype() == DataType::kFloat16) &&
         is_aligned_16(x) && is_aligned_16(y) && x.dtype() == y.dtype() &&
         x.device() == y.device() && x.IsContiguous() && y.IsContiguous() &&
         x.numel() > 0 && y.numel() > 0;
}

inline bool vector(const Tensor& x, const Tensor& v) {
  return compatible(x, v) && v.ndim() == 1 && v.size(0) == x.size(-1);
}

inline void run(Kernel bf16, Kernel fp16, const Tensor& ref, uint64_t grid,
                void* stream, std::initializer_list<Arg> args) {
  std::array<View, 12> views{};
  if (args.size() > views.size()) {
    throw std::logic_error("unexpected kernel arity");
  }
  size_t idx = 0;
  for (const auto& arg : args) {
    views[idx++] = {arg.data, arg.sizes.data(), arg.strides.data()};
  }
  (ref.dtype() == DataType::kBFloat16 ? bf16 : fp16)(views.data(), grid,
                                                     stream);
}

// Grow a persistent float workspace on demand for each `(CUcontext, stream)`
// pair. Split-KV decode then avoids per-step `cudaMalloc` and `cudaFree` for
// any batch size.
inline float* acquire_scratch(void* stream, size_t floats_needed) {
  CUcontext context = nullptr;
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  if (!context) {
    check(cudaFree(0), "init primary context");
    check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  }

  struct Buffer {
    float* ptr{};

    size_t capacity_floats{};

    CUcontext ctx{};

    ~Buffer() {
      if (ptr && cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
        (void)cudaFree(ptr);
        CUcontext popped = nullptr;
        (void)cuCtxPopCurrent(&popped);
      }
    }
  };

  static thread_local std::map<std::pair<CUcontext, void*>, Buffer> pool;
  auto& slot = pool[{context, stream}];
  if (slot.capacity_floats < floats_needed) {
    float* next = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&next),
                     floats_needed * sizeof(float)),
          "paged attention workspace");
    if (slot.ptr) {
      check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)),
            "sync before workspace resize");
      check(cudaFree(slot.ptr), "free old workspace");
    }
    slot.ptr = next;
    slot.capacity_floats = floats_needed;
    slot.ctx = context;
  }
  return slot.ptr;
}

}  // namespace infini::ops::iluvatar_nt
