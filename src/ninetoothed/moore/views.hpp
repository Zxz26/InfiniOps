#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <utility>

#include "data_type.h"
#include "device.h"
#include "moore_kernels.hpp"
#include "tensor.h"

namespace infini::ops::moore_nt {

using KernelFn = void (*)(const ::ninetoothed::moore::View*, uint64_t, void*);

struct Arg {
  const void* data = nullptr;

  std::array<int64_t, 6> sizes{};

  std::array<int64_t, 6> strides{};
};

inline bool is_supported_dtype(DataType dtype) {
  return dtype == DataType::kBFloat16 || dtype == DataType::kFloat16;
}

inline bool is_aligned_16(const Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data()) % 16 == 0;
}

inline bool is_compatible(const Tensor& lhs, const Tensor& rhs) {
  return lhs.device().type() == Device::Type::kMoore &&
         lhs.device() == rhs.device() && lhs.dtype() == rhs.dtype() &&
         is_supported_dtype(lhs.dtype()) && lhs.IsContiguous() &&
         rhs.IsContiguous();
}

inline int64_t dim(const Tensor& tensor, int axis) {
  const int resolved = axis < 0 ? static_cast<int>(tensor.ndim()) + axis : axis;
  return static_cast<int64_t>(tensor.size(resolved));
}

inline int64_t count(const Tensor& tensor) {
  return static_cast<int64_t>(tensor.numel());
}

inline uint64_t div_up(int64_t total, int64_t tile) {
  return static_cast<uint64_t>((total + tile - 1) / tile);
}

inline bool is_row_broadcast(const Tensor& lhs, const Tensor& rhs) {
  if (rhs.ndim() == 0 || rhs.ndim() > lhs.ndim()) {
    return false;
  }
  const int64_t width = dim(lhs, -1);
  if (dim(rhs, -1) != width) {
    return false;
  }
  for (std::size_t axis = 0; axis + 1 < rhs.ndim(); ++axis) {
    if (rhs.size(axis) != 1) {
      return false;
    }
  }
  return true;
}

inline void launch_by_dtype(KernelFn bf16_kernel, KernelFn fp16_kernel,
                            const Tensor& reference, uint64_t grid,
                            void* stream, std::initializer_list<Arg> args) {
  std::array<::ninetoothed::moore::View, 12> views{};
  if (args.size() > views.size()) {
    throw std::logic_error("moore NineToothed kernel arity exceeds 12");
  }
  std::size_t idx = 0;
  for (const auto& arg : args) {
    views[idx++] = {arg.data, arg.sizes.data(), arg.strides.data()};
  }
  if (reference.dtype() == DataType::kBFloat16) {
    bf16_kernel(views.data(), grid, stream);
  } else if (reference.dtype() == DataType::kFloat16) {
    fp16_kernel(views.data(), grid, stream);
  } else {
    throw std::invalid_argument(
        "moore NineToothed kernels require BF16 or FP16 tensors");
  }
}

// Grow a persistent float workspace on demand for each `(MUcontext, stream)`
// pair. Split-KV decode then avoids per-step `musaMalloc` and `musaFree` for
// any batch size.
inline float* acquire_scratch(void* stream, std::size_t floats_needed) {
  using namespace ::ninetoothed::moore;

  MUcontext context = nullptr;
  check(muCtxGetCurrent(&context), "muCtxGetCurrent");
  if (!context) {
    check(musaFree(0), "init primary context");
    check(muCtxGetCurrent(&context), "muCtxGetCurrent");
  }

  struct Buffer {
    float* ptr = nullptr;

    std::size_t capacity_floats = 0;

    MUcontext ctx = nullptr;

    ~Buffer() {
      if (ptr && muCtxPushCurrent(ctx) == MUSA_SUCCESS) {
        (void)musaFree(ptr);
        MUcontext popped = nullptr;
        (void)muCtxPopCurrent(&popped);
      }
    }
  };

  static thread_local std::map<std::pair<MUcontext, void*>, Buffer> pool;
  auto& slot = pool[{context, stream}];
  if (slot.capacity_floats < floats_needed) {
    float* next = nullptr;
    check(musaMalloc(reinterpret_cast<void**>(&next),
                     floats_needed * sizeof(float)),
          "paged decode workspace");
    if (slot.ptr) {
      check(musaStreamSynchronize(static_cast<musaStream_t>(stream)),
            "sync before workspace resize");
      check(musaFree(slot.ptr), "free old workspace");
    }
    slot.ptr = next;
    slot.capacity_floats = floats_needed;
    slot.ctx = context;
  }
  return slot.ptr;
}

}  // namespace infini::ops::moore_nt
