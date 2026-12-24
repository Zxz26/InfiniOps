#ifndef INFINI_OPS_MOORE_MROPE_KERNEL_H_
#define INFINI_OPS_MOORE_MROPE_KERNEL_H_

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/mrope/kernel.h"

namespace infini::ops {

template <>
class Operator<Mrope, Device::Type::kMoore>
    : public CudaMrope<Runtime<Device::Type::kMoore>> {
 public:
  using CudaMrope<Runtime<Device::Type::kMoore>>::CudaMrope;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MOORE_MROPE_KERNEL_H_
