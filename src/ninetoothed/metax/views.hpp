#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

#include "data_type.h"
#include "device.h"
#include "metax_kernels.hpp"
#include "tensor.h"

namespace infini::ops::metax_nt {

using KernelFn = void (*)(const ::ninetoothed::metax::View*, uint64_t, void*);

struct Arg {
  static constexpr std::size_t kMaxRank = 6;

  const void* data = nullptr;

  std::size_t ndim = 0;

  std::array<int64_t, kMaxRank> sizes{};

  std::array<int64_t, kMaxRank> strides{};

  Arg(const void* ptr, std::initializer_list<int64_t> s = {},
      std::initializer_list<int64_t> st = {})
      : data(ptr), ndim(s.size()) {
    if (s.size() > kMaxRank || st.size() > kMaxRank) {
      throw std::invalid_argument("metax NineToothed view rank exceeds limit");
    }
    std::size_t idx = 0;
    for (int64_t val : s) {
      sizes[idx++] = val;
    }
    idx = 0;
    for (int64_t val : st) {
      strides[idx++] = val;
    }
  }

  ::ninetoothed::metax::View view() const {
    return {data, ndim == 0 ? nullptr : sizes.data(),
            ndim == 0 ? nullptr : strides.data()};
  }
};

inline Arg ptr_arg(const void* ptr) { return Arg{ptr, {1}, {1}}; }

inline std::size_t align_up(std::size_t n, std::size_t align = 256) {
  return (n + align - 1) & ~(align - 1);
}

inline bool is_supported_dtype(DataType dtype) {
  return dtype == DataType::kBFloat16 || dtype == DataType::kFloat16;
}

inline bool is_aligned_16(const Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data()) % 16 == 0;
}

inline bool is_compatible(const Tensor& lhs, const Tensor& rhs) {
  return lhs.device().type() == Device::Type::kMetax &&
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

inline void launch_raw(KernelFn kernel, uint64_t grid, void* stream,
                       std::initializer_list<Arg> args) {
  constexpr std::size_t kMaxArgs = 32;
  if (args.size() > kMaxArgs) {
    throw std::invalid_argument("metax NineToothed view count exceeds limit");
  }
  std::array<::ninetoothed::metax::View, kMaxArgs> views{};
  std::size_t idx = 0;
  for (const auto& arg : args) {
    views[idx++] = arg.view();
  }
  kernel(views.data(), grid, stream);
}

inline void launch_by_dtype(KernelFn bf16_kernel, KernelFn fp16_kernel,
                            const Tensor& reference, uint64_t grid,
                            void* stream, std::initializer_list<Arg> args) {
  if (reference.dtype() == DataType::kBFloat16) {
    launch_raw(bf16_kernel, grid, stream, args);
  } else if (reference.dtype() == DataType::kFloat16) {
    launch_raw(fp16_kernel, grid, stream, args);
  } else {
    throw std::invalid_argument(
        "metax NineToothed kernels require BF16 or FP16 tensors");
  }
}

}  // namespace infini::ops::metax_nt
