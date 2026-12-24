#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/silu_and_mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarSiluAndMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_silu_and_mul_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_silu_and_mul_fp16;
};

}  // namespace detail

template <>
class Operator<SiluAndMul, Device::Type::kIluvatar, 9>
    : public triton_aot::SiluAndMulDispatch<detail::IluvatarSiluAndMulBackend> {
 public:
  using SiluAndMulDispatch::SiluAndMulDispatch;
  using SiluAndMulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
