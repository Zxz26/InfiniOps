#ifndef INFINI_OPS_NINETOOTHED_ASCEND_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_FUSED_GATED_DELTA_NET_GATING_H_

#include <cstdint>
#include <stdexcept>

#include "acl/acl.h"
#include "base/fused_gated_delta_net_gating.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kAscend, 9>
    : public FusedGatedDeltaNetGating {
 public:
  using FusedGatedDeltaNetGating::FusedGatedDeltaNetGating;

  static bool supports(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias,
                       float beta, float threshold, Tensor g,
                       Tensor beta_output) {
    if (a.device().type() != Device::Type::kAscend ||
        b.device().type() != Device::Type::kAscend ||
        A_log.device().type() != Device::Type::kAscend ||
        dt_bias.device().type() != Device::Type::kAscend ||
        g.device().type() != Device::Type::kAscend ||
        beta_output.device().type() != Device::Type::kAscend) {
      return false;
    }
    const auto dt = a.dtype();
    if (dt != DataType::kBFloat16 && dt != DataType::kFloat16) {
      return false;
    }
    if (b.dtype() != dt || A_log.dtype() != dt || dt_bias.dtype() != dt ||
        g.dtype() != DataType::kFloat32 ||
        beta_output.dtype() != DataType::kFloat32) {
      return false;
    }
    if (a.ndim() != 3 || a.size(2) == 0 || a.size(2) > 256) {
      return false;
    }
    if (!A_log.IsContiguous() || !dt_bias.IsContiguous() || !a.IsContiguous() ||
        !b.IsContiguous() || !g.IsContiguous() || !beta_output.IsContiguous()) {
      return false;
    }
    return beta > 0.0f && threshold >= 15.0f;
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float /*threshold*/, Tensor g,
                  Tensor beta_output) const override {
    if (a.numel() == 0) return;
    const int64_t rows = static_cast<int64_t>(a.size(0) * a.size(1));
    const int64_t hv = static_cast<int64_t>(a.size(2));
    const auto launch = a.dtype() == DataType::kFloat16
                            ? launch_nt_ascend_gdn_gating_fp16
                            : launch_nt_ascend_gdn_gating_bf16;
    const int status =
        launch(reinterpret_cast<int64_t>(A_log.data()),
               reinterpret_cast<int64_t>(a.data()),
               reinterpret_cast<int64_t>(b.data()),
               reinterpret_cast<int64_t>(dt_bias.data()),
               reinterpret_cast<int64_t>(g.data()),
               reinterpret_cast<int64_t>(beta_output.data()), rows, hv, beta,
               static_cast<aclrtStream>(stream_));
    if (status != 0) {
      throw std::runtime_error(
          "NineToothed Ascend FusedGatedDeltaNetGating launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_FUSED_GATED_DELTA_NET_GATING_H_
