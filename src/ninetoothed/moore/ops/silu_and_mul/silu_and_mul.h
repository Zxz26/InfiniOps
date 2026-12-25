#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/silu_and_mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreSiluAndMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  static constexpr int64_t kMinRows = 512;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::moore::nt_moore_silu_and_mul_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::moore::nt_moore_silu_and_mul_fp16;
};

}  // namespace detail

template <>
class Operator<SiluAndMul, Device::Type::kMoore, 9>
    : public triton_aot::SiluAndMulDispatch<detail::MooreSiluAndMulBackend> {
 public:
  using SiluAndMulDispatch::SiluAndMulDispatch;
  using SiluAndMulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
