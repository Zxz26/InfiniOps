#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_MUL_MUL_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_MUL_MUL_H_

#include <cstddef>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  static constexpr std::size_t kMinElements = 65536;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_mul_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_mul_fp16;
};

}  // namespace detail

template <>
class Operator<Mul, Device::Type::kIluvatar, 9>
    : public triton_aot::MulDispatch<detail::IluvatarMulBackend> {
 public:
  using MulDispatch::MulDispatch;
  using MulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_MUL_MUL_H_
