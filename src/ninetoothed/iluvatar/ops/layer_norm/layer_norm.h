#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_LAYER_NORM_LAYER_NORM_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_LAYER_NORM_LAYER_NORM_H_

#include <cstdint>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/layer_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarLayerNormTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr int64_t kExactWidth = 3584;
  static constexpr int64_t kMinRows = 32;
  static constexpr int64_t kMaxRows = 192;

  static constexpr auto bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_layer_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_layer_fp16;
  }
};

}  // namespace detail

template <>
class Operator<LayerNorm, Device::Type::kIluvatar, 9>
    : public ninetoothed::LayerNormDispatch<detail::IluvatarLayerNormTraits> {
 public:
  using LayerNormDispatch::LayerNormDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_LAYER_NORM_LAYER_NORM_H_
