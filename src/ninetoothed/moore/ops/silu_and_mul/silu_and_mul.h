#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/silu_and_mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreSiluAndMulTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr ninetoothed::SiluAndMulMode kMode =
      ninetoothed::SiluAndMulMode::kPtr2D;
  static constexpr int64_t kBlock = 2048;
  static constexpr int64_t kMinHalfWidth = 1024;
  static constexpr int64_t kMinRows = 32;
  static constexpr bool kAllowRow16Wide = false;
  static constexpr int64_t kMaxInputElems = 2147475456;

  static constexpr auto bf16() {
    return ::ninetoothed::moore::nt_moore_silu_and_mul_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::moore::nt_moore_silu_and_mul_fp16;
  }
};

}  // namespace detail

template <>
class Operator<SiluAndMul, Device::Type::kMoore, 9>
    : public ninetoothed::SiluAndMulDispatch<detail::MooreSiluAndMulTraits> {
 public:
  using SiluAndMulDispatch::SiluAndMulDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
