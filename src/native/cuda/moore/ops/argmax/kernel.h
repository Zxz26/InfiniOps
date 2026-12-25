#ifndef INFINI_OPS_MOORE_ARGMAX_KERNEL_H_
#define INFINI_OPS_MOORE_ARGMAX_KERNEL_H_

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include <musa.h>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#if defined(MUSA_VERSION) && MUSA_VERSION < 50000
#include <musa_bf16.h>

#include <cub/util_type.cuh>

namespace cub {

template <>
struct FpLimits<__mt_bfloat16> {
  static __host__ __device__ __forceinline__ __mt_bfloat16 Max() {
    unsigned short max_word = 0x7F7F;
    return reinterpret_cast<__mt_bfloat16&>(max_word);
  }
  static __host__ __device__ __forceinline__ __mt_bfloat16 Lowest() {
    unsigned short lowest_word = 0xFF7F;
    return reinterpret_cast<__mt_bfloat16&>(lowest_word);
  }
};

template <>
struct NumericTraits<__mt_bfloat16>
    : BaseTraits<FLOATING_POINT, true, false, unsigned short, __mt_bfloat16> {};

}  // namespace cub
#endif

#include "native/cuda/ops/argmax/kernel.h"

namespace infini::ops {

template <>
class Operator<Argmax, Device::Type::kMoore>
    : public CudaArgmax<Runtime<Device::Type::kMoore>> {
 public:
  using CudaArgmax<Runtime<Device::Type::kMoore>>::CudaArgmax;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MOORE_ARGMAX_KERNEL_H_
