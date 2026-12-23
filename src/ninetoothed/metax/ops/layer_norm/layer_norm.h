#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_LAYER_NORM_LAYER_NORM_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_LAYER_NORM_LAYER_NORM_H_

#include <cstdint>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/layer_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxLayerNormTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr int64_t kExactWidth = 0;
  static constexpr int64_t kMinRows = 1;
  static constexpr int64_t kMaxRows = 0;

  static constexpr auto bf16() {
    return ::ninetoothed::metax::nt_metax_layer_norm_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::metax::nt_metax_layer_norm_fp16;
  }
};

}  // namespace detail

template <>
class Operator<LayerNorm, Device::Type::kMetax, 9>
    : public ninetoothed::LayerNormDispatch<detail::MetaxLayerNormTraits> {
 public:
  using LayerNormDispatch::LayerNormDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_LAYER_NORM_LAYER_NORM_H_
