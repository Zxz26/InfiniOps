#ifndef INFINI_OPS_NINETOOTHED_ASCEND_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_FUSED_ADD_RMS_NORM_H_

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "acl/acl.h"
#include "base/fused_add_rms_norm.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kAscend, 9>
    : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;

  using FusedAddRmsNorm::operator();

  static bool supports(const Tensor input, const Tensor residual,
                       const std::optional<Tensor> weight, float) {
    const auto dt = input.dtype();
    return input.ndim() >= 2 && input.shape() == residual.shape() &&
           (dt == DataType::kBFloat16 || dt == DataType::kFloat16) &&
           residual.dtype() == dt && input.IsContiguous() &&
           residual.IsContiguous() && weight.has_value() &&
           weight->ndim() == 1 && weight->size(0) == input.size(-1) &&
           weight->dtype() == dt && weight->IsContiguous() &&
           input.size(-1) <= 5120 && input.numel() > 0 &&
           // Native ACLNN overtakes above 768 rows (notably FP16) on 910B2.
           input.numel() / input.size(-1) <= 768;
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t n = static_cast<int64_t>(input.size(-1));
    const int64_t m = static_cast<int64_t>(input.numel()) / n;
    const auto launch = (input.dtype() == DataType::kFloat16)
                            ? launch_nt_ascend_fused_add_rms_norm_fp16
                            : launch_nt_ascend_fused_add_rms_norm_bf16;
    const int rc = launch(reinterpret_cast<int64_t>(input.data()),
                          reinterpret_cast<int64_t>(residual.data()),
                          reinterpret_cast<int64_t>(weight->data()), epsilon,
                          reinterpret_cast<int64_t>(residual.data()),
                          reinterpret_cast<int64_t>(input.data()), m, n, n, 1,
                          m, n, n, 1, n, 1, m, n, n, 1, m, n, n, 1, stream);
    if (rc != 0) {
      throw std::runtime_error(
          "NineToothed Ascend `FusedAddRmsNorm` launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_FUSED_ADD_RMS_NORM_H_
