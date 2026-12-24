#ifndef INFINI_OPS_NINETOOTHED_TRITON_VIEWS_HPP_
#define INFINI_OPS_NINETOOTHED_TRITON_VIEWS_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>

#include "../tensor.h"
#include "data_type.h"
#include "device.h"

namespace infini::ops::triton_aot {

template <typename ViewT>
using TritonKernelFn = void (*)(const ViewT*, uint64_t, void*);

template <typename ViewT>
struct TritonArg {
  static constexpr std::size_t kMaxRank = 6;

  const void* data = nullptr;
  std::size_t ndim = 0;
  std::array<int64_t, kMaxRank> sizes{};
  std::array<int64_t, kMaxRank> strides{};

  TritonArg(const void* ptr, std::initializer_list<int64_t> s = {},
            std::initializer_list<int64_t> st = {})
      : data(ptr), ndim(s.size()) {
    if (s.size() > kMaxRank || st.size() > kMaxRank) {
      throw std::invalid_argument("NineToothed view rank exceeds limit");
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

  ViewT view() const {
    return {data, ndim == 0 ? nullptr : sizes.data(),
            ndim == 0 ? nullptr : strides.data()};
  }
};

template <typename ViewT>
inline TritonArg<ViewT> ptr_arg(const void* ptr) {
  return TritonArg<ViewT>{ptr, {1}, {1}};
}

inline std::size_t align_up(std::size_t n, std::size_t align = 256) {
  return (n + align - 1) & ~(align - 1);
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

inline bool is_bf16_or_fp16(DataType dtype) {
  return dtype == DataType::kBFloat16 || dtype == DataType::kFloat16;
}

inline bool is_aligned_16(const Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data()) % 16 == 0;
}

template <typename... Ts>
inline bool all_aligned_16(const Ts&... tensors) {
  return (... && is_aligned_16(tensors));
}

template <typename... Ts>
inline bool all_on_device(Device::Type dev_type, const Tensor& first,
                          const Ts&... rest) {
  return first.device().type() == dev_type &&
         (... && (rest.device() == first.device()));
}

template <typename... Ts>
inline bool all_same_dtype(const Tensor& first, const Ts&... rest) {
  return is_bf16_or_fp16(first.dtype()) &&
         (... && (rest.dtype() == first.dtype()));
}

template <typename... Ts>
inline bool all_contiguous(const Ts&... tensors) {
  return (... && tensors.IsContiguous());
}

inline bool is_i32_contig(const Tensor& tensor) {
  return tensor.dtype() == DataType::kInt32 && tensor.IsContiguous();
}

template <typename... Ts>
inline bool all_i32_contig(const Ts&... tensors) {
  return (... && is_i32_contig(tensors));
}

template <typename T, typename = void>
struct MinElementsPolicy {
  static constexpr int64_t kValue = 2048;
};

template <typename T>
struct MinElementsPolicy<T, std::void_t<decltype(T::kMinElements)>> {
  static constexpr int64_t kValue = T::kMinElements;
};

template <typename T, typename = void>
struct MinRowsPolicy {
  static constexpr int64_t kValue = 1;
};

template <typename T>
struct MinRowsPolicy<T, std::void_t<decltype(T::kMinRows)>> {
  static constexpr int64_t kValue = T::kMinRows;
};

template <typename ViewT>
inline void launch_raw(TritonKernelFn<ViewT> kernel, uint64_t grid,
                       void* stream,
                       std::initializer_list<TritonArg<ViewT>> args) {
  constexpr std::size_t kMaxArgs = 32;
  if (args.size() > kMaxArgs) {
    throw std::invalid_argument("NineToothed view count exceeds limit");
  }
  std::array<ViewT, kMaxArgs> views{};
  std::size_t idx = 0;
  for (const auto& arg : args) {
    views[idx++] = arg.view();
  }
  kernel(views.data(), grid, stream);
}

template <typename ViewT>
inline void launch_by_dtype(TritonKernelFn<ViewT> bf16_kernel,
                            TritonKernelFn<ViewT> fp16_kernel,
                            const Tensor& reference, uint64_t grid,
                            void* stream,
                            std::initializer_list<TritonArg<ViewT>> args) {
  if (reference.dtype() == DataType::kBFloat16) {
    launch_raw(bf16_kernel, grid, stream, args);
  } else if (reference.dtype() == DataType::kFloat16) {
    launch_raw(fp16_kernel, grid, stream, args);
  } else {
    throw std::invalid_argument(
        "NineToothed Triton AOT kernels require BF16 or FP16 tensors");
  }
}

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_TRITON_VIEWS_HPP_
