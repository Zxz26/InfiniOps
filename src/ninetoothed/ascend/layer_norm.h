#ifndef INFINI_OPS_NINETOOTHED_ASCEND_LAYER_NORM_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_LAYER_NORM_H_

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "acl/acl.h"
#include "base/layer_norm.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend, 9> : public LayerNorm {
 public:
  using LayerNorm::LayerNorm;

  using LayerNorm::operator();

  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float,
                       const Tensor out) {
    const auto dt = input.dtype();
    return input.ndim() >= 2 && input.shape() == out.shape() &&
           (dt == DataType::kBFloat16 || dt == DataType::kFloat16) &&
           weight.dtype() == dt && out.dtype() == dt && input.IsContiguous() &&
           weight.IsContiguous() && out.IsContiguous() && weight.ndim() == 1 &&
           weight.size(0) == input.size(-1) && bias.has_value() &&
           bias->dtype() == dt && bias->IsContiguous() && bias->ndim() == 1 &&
           bias->size(0) == input.size(-1) && input.size(-1) <= 4608 &&
           out.numel() > 0;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t n = static_cast<int64_t>(out.size(-1));
    const int64_t m = static_cast<int64_t>(out.numel()) / n;
    const auto launch = (input.dtype() == DataType::kFloat16)
                            ? launch_nt_ascend_layer_norm_fp16
                            : launch_nt_ascend_layer_norm_bf16;
    const int rc = launch(reinterpret_cast<int64_t>(input.data()),
                          reinterpret_cast<int64_t>(weight.data()),
                          reinterpret_cast<int64_t>(bias->data()), eps,
                          reinterpret_cast<int64_t>(out.data()), m, n, n, 1, n,
                          1, n, 1, m, n, n, 1, stream);
    if (rc != 0) {
      throw std::runtime_error("NineToothed Ascend `LayerNorm` launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_LAYER_NORM_H_
