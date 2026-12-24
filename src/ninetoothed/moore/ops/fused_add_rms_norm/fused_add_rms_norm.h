#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_ADD_RMS_NORM_H_

#include "moore_kernels.hpp"
#include "ninetoothed/ops/fused_add_rms_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFusedAddRmsNormBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::moore::nt_moore_fused_add_rms_norm_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::moore::nt_moore_fused_add_rms_norm_fp16;
};

}  // namespace detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kMoore, 9>
    : public triton_aot::FusedAddRmsNormDispatch<
          detail::MooreFusedAddRmsNormBackend> {
 public:
  using FusedAddRmsNormDispatch::FusedAddRmsNormDispatch;
  using FusedAddRmsNormDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_ADD_RMS_NORM_H_
