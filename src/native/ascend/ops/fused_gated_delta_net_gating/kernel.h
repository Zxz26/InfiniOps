#ifndef INFINI_OPS_ASCEND_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_
#define INFINI_OPS_ASCEND_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_

#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "base/fused_gated_delta_net_gating.h"
#include "native/ascend/aclnn_helpers_.h"
#include "native/ascend/common.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kAscend>
    : public FusedGatedDeltaNetGating {
 public:
  Operator(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
           float threshold, Tensor g, Tensor beta_output)
      : FusedGatedDeltaNetGating(A_log, a, b, dt_bias, beta, threshold, g,
                                 beta_output) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float threshold, Tensor g,
                  Tensor beta_output) const override {
    if (a.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t B = static_cast<int64_t>(a.size(0));
    const int64_t S = static_cast<int64_t>(a.size(1));
    const int64_t Hv = static_cast<int64_t>(a.size(2));
    const size_t total = static_cast<size_t>(B * S * Hv);
    const std::vector<int64_t> shape3{B, S, Hv};
    const std::vector<int64_t> shape1{Hv};

    const size_t n_total_bytes = total * sizeof(float);
    const size_t n_hv_bytes = static_cast<size_t>(Hv) * sizeof(float);
    ascend::BumpArena temp(
        stream,
        ascend::AlignUp(n_total_bytes) * 4 + ascend::AlignUp(n_hv_bytes) * 4,
        "gdn_gating_temp");

    void* a_f32_buf = temp.Alloc(n_total_bytes);
    void* b_f32_buf = temp.Alloc(n_total_bytes);
    void* x_f32_buf = temp.Alloc(n_total_bytes);
    void* sp_f32_buf = temp.Alloc(n_total_bytes);
    void* alog_f32_buf = temp.Alloc(n_hv_bytes);
    void* dtb_f32_buf = temp.Alloc(n_hv_bytes);
    void* exp_a_buf = temp.Alloc(n_hv_bytes);
    void* neg_exp_a_buf = temp.Alloc(n_hv_bytes);

    auto t_a_in = ascend::OwnAclTensor(ascend::BuildAclTensor(a));
    auto t_b_in = ascend::OwnAclTensor(ascend::BuildAclTensor(b));
    auto t_alog_in = ascend::OwnAclTensor(ascend::BuildAclTensor(A_log));
    auto t_dtb_in = ascend::OwnAclTensor(ascend::BuildAclTensor(dt_bias));
    auto t_g_out = ascend::OwnAclTensor(ascend::BuildAclTensor(g));
    auto t_beta_out = ascend::OwnAclTensor(ascend::BuildAclTensor(beta_output));

    auto t_a_f32 = ascend::MakeContigAclTensor(a_f32_buf, shape3, ACL_FLOAT);
    auto t_b_f32 = ascend::MakeContigAclTensor(b_f32_buf, shape3, ACL_FLOAT);
    auto t_x_f32 = ascend::MakeContigAclTensor(x_f32_buf, shape3, ACL_FLOAT);
    auto t_sp_f32 = ascend::MakeContigAclTensor(sp_f32_buf, shape3, ACL_FLOAT);
    auto t_alog_f32 =
        ascend::MakeContigAclTensor(alog_f32_buf, shape1, ACL_FLOAT);
    auto t_dtb_f32 =
        ascend::MakeContigAclTensor(dtb_f32_buf, shape1, ACL_FLOAT);
    auto t_exp_a = ascend::MakeContigAclTensor(exp_a_buf, shape1, ACL_FLOAT);
    auto t_neg_exp_a =
        ascend::MakeContigAclTensor(neg_exp_a_buf, shape1, ACL_FLOAT);

    ascend::RunCast(t_a_in.get(), ACL_FLOAT, t_a_f32.get(), stream);
    ascend::RunCast(t_b_in.get(), ACL_FLOAT, t_b_f32.get(), stream);
    ascend::RunCast(t_alog_in.get(), ACL_FLOAT, t_alog_f32.get(), stream);
    ascend::RunCast(t_dtb_in.get(), ACL_FLOAT, t_dtb_f32.get(), stream);

    // x = a + dt_bias, sp = softplus(x, beta, threshold)
    ascend::RunAdd(t_a_f32.get(), t_dtb_f32.get(), t_x_f32.get(), stream);
    ascend::RunSoftplus(t_x_f32.get(), beta, threshold, t_sp_f32.get(), stream);

    // g = -exp(A_log) * sp
    ascend::RunExp(t_alog_f32.get(), t_exp_a.get(), stream);
    ascend::RunNeg(t_exp_a.get(), t_neg_exp_a.get(), stream);
    ascend::RunMul(t_sp_f32.get(), t_neg_exp_a.get(), t_g_out.get(), stream);

    // beta_output = sigmoid(b)
    ascend::RunSigmoid(t_b_f32.get(), t_beta_out.get(), stream);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_
