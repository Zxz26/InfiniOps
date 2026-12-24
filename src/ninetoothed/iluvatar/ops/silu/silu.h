#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_SILU_SILU_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_SILU_SILU_H_

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/silu/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarSiluBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  static constexpr int64_t kMinElements = 4096;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_silu_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_silu_fp16;
};

}  // namespace detail

template <>
class Operator<Silu, Device::Type::kIluvatar, 9>
    : public triton_aot::SiluDispatch<detail::IluvatarSiluBackend> {
 public:
  using SiluDispatch::SiluDispatch;
  using SiluDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_SILU_SILU_H_
