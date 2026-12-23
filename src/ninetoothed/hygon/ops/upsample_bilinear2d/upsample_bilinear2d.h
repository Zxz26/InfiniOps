#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_UPSAMPLE_BILINEAR2D_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_UPSAMPLE_BILINEAR2D_H_

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/upsample_bilinear2d/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonUpsampleBilinear2dBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::hygon::nt_hygon_upsample_bilinear2d_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::hygon::nt_hygon_upsample_bilinear2d_fp16;
};

}  // namespace detail

template <>
class Operator<UpsampleBilinear2d, Device::Type::kHygon, 9>
    : public triton_aot::UpsampleBilinear2dDispatch<
          detail::HygonUpsampleBilinear2dBackend> {
 public:
  using UpsampleBilinear2dDispatch::UpsampleBilinear2dDispatch;
  using UpsampleBilinear2dDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_UPSAMPLE_BILINEAR2D_H_
