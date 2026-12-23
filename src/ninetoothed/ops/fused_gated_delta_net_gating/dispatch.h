#ifndef INFINI_OPS_NINETOOTHED_OPS_FUSED_GATED_DELTA_NET_GATING_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_FUSED_GATED_DELTA_NET_GATING_DISPATCH_H_

#include <cstdint>

#include "base/fused_gated_delta_net_gating.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Backend>
class FusedGatedDeltaNetGatingDispatch : public FusedGatedDeltaNetGating {
 public:
  using FusedGatedDeltaNetGating::FusedGatedDeltaNetGating;
  using FusedGatedDeltaNetGating::operator();

  bool capture_safe() const override { return true; }

  static bool supports(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float,
                       float, Tensor g, Tensor beta_output) {
    return all_on_device(Backend::kDevice, a, b, A_log, dt_bias, g,
                         beta_output) &&
           all_same_dtype(a, b, A_log, dt_bias) &&
           g.dtype() == DataType::kFloat32 &&
           beta_output.dtype() == DataType::kFloat32 &&
           all_contiguous(A_log, a, b, dt_bias, g, beta_output) &&
           all_aligned_16(A_log, a, b, dt_bias, g, beta_output) &&
           a.numel() > 0;
  }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float threshold, Tensor g,
                  Tensor beta_output) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t total = count(a);
    const int64_t hidden = dim(a, 2);
    const uint64_t grid = div_up(total, 256);
    launch_by_dtype<View>(
        Backend::kKernelBf16, Backend::kKernelFp16, a, grid, stream_,
        {ptr_arg<View>(A_log.data()), ptr_arg<View>(a.data()),
         ptr_arg<View>(b.data()), ptr_arg<View>(dt_bias.data()),
         ptr_arg<View>(g.data()), ptr_arg<View>(beta_output.data()),
         Arg{&total}, Arg{&hidden}, Arg{&beta}, Arg{&threshold}});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_FUSED_GATED_DELTA_NET_GATING_DISPATCH_H_
