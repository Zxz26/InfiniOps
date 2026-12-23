#pragma once

#include <cstdint>

#include "base/fused_gated_delta_net_gating.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kMetax, 9>
    : public FusedGatedDeltaNetGating {
 public:
  using FusedGatedDeltaNetGating::FusedGatedDeltaNetGating;

  using FusedGatedDeltaNetGating::operator();

  bool capture_safe() const override { return true; }

  static bool supports(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float,
                       float, Tensor g, Tensor beta_output) {
    using namespace metax_nt;
    return is_compatible(a, b) && is_compatible(a, A_log) &&
           is_compatible(a, dt_bias) && g.device() == a.device() &&
           beta_output.device() == a.device() &&
           g.dtype() == DataType::kFloat32 &&
           beta_output.dtype() == DataType::kFloat32 && g.IsContiguous() &&
           beta_output.IsContiguous() && is_aligned_16(A_log) &&
           is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(dt_bias) &&
           is_aligned_16(g) && is_aligned_16(beta_output) && a.numel() > 0;
  }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float threshold, Tensor g,
                  Tensor beta_output) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t total = count(a);
    const int64_t hidden = dim(a, 2);
    const uint64_t grid = div_up(total, 256);
    launch_by_dtype(nt_metax_gdn_gating_bf16, nt_metax_gdn_gating_fp16, a, grid,
                    stream_,
                    {ptr_arg(A_log.data()), ptr_arg(a.data()),
                     ptr_arg(b.data()), ptr_arg(dt_bias.data()),
                     ptr_arg(g.data()), ptr_arg(beta_output.data()),
                     Arg{&total}, Arg{&hidden}, Arg{&beta}, Arg{&threshold}});
  }
};

}  // namespace infini::ops
