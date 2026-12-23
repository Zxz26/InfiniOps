#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_UPSAMPLE_BILINEAR2D_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_UPSAMPLE_BILINEAR2D_H_

#include "metax_kernels.hpp"
#include "ninetoothed/ops/upsample_bilinear2d/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxUpsampleBilinear2dBackend {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::metax::nt_metax_upsample_bilinear2d_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::metax::nt_metax_upsample_bilinear2d_fp16;
};

}  // namespace detail

template <>
class Operator<UpsampleBilinear2d, Device::Type::kMetax, 9>
    : public ninetoothed::UpsampleBilinear2dDispatch<
          detail::MetaxUpsampleBilinear2dBackend> {
 public:
  using UpsampleBilinear2dDispatch::UpsampleBilinear2dDispatch;
  using UpsampleBilinear2dDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_UPSAMPLE_BILINEAR2D_H_
