#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

#include "data_type.h"
#include "device.h"
#include "nvidia_kernels.hpp"
#include "tensor.h"

namespace infini::ops::nvidia_nt {

using KernelFn = void (*)(const ::ninetoothed::nvidia::View*, uint64_t, void*);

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
      throw std::invalid_argument("nvidia NineToothed view rank exceeds limit");
    }
    std::size_t idx = 0;
    for (int64_t value : s) {
      sizes[idx++] = value;
    }
    idx = 0;
    for (int64_t value : st) {
      strides[idx++] = value;
    }
  }

  ::ninetoothed::nvidia::View view() const {
    return {data, ndim == 0 ? nullptr : sizes.data(),
            ndim == 0 ? nullptr : strides.data()};
  }
};

inline bool is_supported_dtype(DataType dtype) {
  return dtype == DataType::kBFloat16 || dtype == DataType::kFloat16;
}

inline bool is_aligned_16(const Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data()) % 16 == 0;
}

inline bool is_compatible(const Tensor& lhs, const Tensor& rhs) {
  return lhs.device().type() == Device::Type::kNvidia &&
         lhs.device() == rhs.device() && lhs.dtype() == rhs.dtype() &&
         is_supported_dtype(lhs.dtype()) && lhs.IsContiguous() &&
         rhs.IsContiguous();
}

inline int64_t dim(const Tensor& tensor, int axis) {
  const int resolved =
      axis < 0 ? static_cast<int>(tensor.ndim()) + axis : axis;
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
  constexpr std::size_t kMaxArgs = 8;
  if (args.size() > kMaxArgs) {
    throw std::invalid_argument("nvidia NineToothed view count exceeds limit");
  }
  std::array<::ninetoothed::nvidia::View, kMaxArgs> views{};
  std::size_t idx = 0;
  for (const auto& arg : args) {
    views[idx++] = arg.view();
  }
  if (reference.dtype() == DataType::kBFloat16) {
    bf16_kernel(views.data(), grid, stream);
  } else if (reference.dtype() == DataType::kFloat16) {
    fp16_kernel(views.data(), grid, stream);
  } else {
    throw std::invalid_argument(
        "nvidia NineToothed kernels require BF16 or FP16 tensors");
  }
}

}  // namespace infini::ops::nvidia_nt
