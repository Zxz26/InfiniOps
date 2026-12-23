#ifndef INFINI_OPS_NINETOOTHED_OPS_RECURRENT_GATED_DELTA_RULE_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_RECURRENT_GATED_DELTA_RULE_DISPATCH_H_

#include <cstdint>
#include <optional>

#include "base/recurrent_gated_delta_rule.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Backend>
class RecurrentGatedDeltaRuleDispatch : public RecurrentGatedDeltaRule {
 public:
  using RecurrentGatedDeltaRule::RecurrentGatedDeltaRule;
  using RecurrentGatedDeltaRule::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state, bool) {
    if (!initial_state_indices.has_value() ||
        !final_state_indices.has_value() || final_state.has_value()) {
      return false;
    }
    if (!all_on_device(Backend::kDevice, q, k, v, g, beta, initial_state,
                       out) ||
        !all_same_dtype(q, k, v, initial_state, out) ||
        g.dtype() != DataType::kFloat32 || beta.dtype() != DataType::kFloat32 ||
        !all_aligned_16(q, k, v, initial_state, out) ||
        !all_i32_contig(*initial_state_indices, *final_state_indices)) {
      return false;
    }
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || out.ndim() != 4 ||
        g.ndim() != 3 || beta.ndim() != 3 || initial_state.ndim() != 4 ||
        q.size(1) != 1 || q.size(3) != 128 || k.size(3) != 128 ||
        v.size(3) != 128 || out.size(3) != 128 ||
        initial_state.size(2) != 128 || initial_state.size(3) != 128 ||
        !initial_state.IsContiguous() || v.size(2) % q.size(2) != 0) {
      return false;
    }
    auto valid_decode_4d = [](const Tensor& t) {
      return t.strides()[3] == 1 && t.strides()[0] % 16 == 0 &&
             t.strides()[2] % 16 == 0;
    };
    return valid_decode_4d(q) && valid_decode_4d(k) && valid_decode_4d(v) &&
           valid_decode_4d(out);
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor>, bool use_qk_l2norm) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t b_req = dim(q, 0);
    const int64_t hk = dim(q, 2);
    const int64_t hv = dim(v, 2);
    const int64_t group_ratio = hv / hk;
    const int64_t use_l2 = use_qk_l2norm ? 1 : 0;

    const int64_t q_s0 = q.strides()[0];
    const int64_t q_s2 = q.strides()[2];
    const int64_t k_s0 = k.strides()[0];
    const int64_t k_s2 = k.strides()[2];
    const int64_t v_s0 = v.strides()[0];
    const int64_t v_s2 = v.strides()[2];
    const int64_t g_s0 = g.strides()[0];
    const int64_t g_s2 = g.strides()[2];
    const int64_t b_s0 = beta.strides()[0];
    const int64_t b_s2 = beta.strides()[2];
    const int64_t o_s0 = out.strides()[0];
    const int64_t o_s2 = out.strides()[2];

    const uint64_t grid = static_cast<uint64_t>(b_req * hv * 4);
    launch_by_dtype<View>(Backend::kKernelBf16, Backend::kKernelFp16, q, grid,
                          stream_,
                          {ptr_arg<View>(q.data()),
                           ptr_arg<View>(k.data()),
                           ptr_arg<View>(v.data()),
                           ptr_arg<View>(g.data()),
                           ptr_arg<View>(beta.data()),
                           ptr_arg<View>(initial_state.data()),
                           ptr_arg<View>(initial_state_indices->data()),
                           ptr_arg<View>(final_state_indices->data()),
                           ptr_arg<View>(out.data()),
                           Arg{&hv},
                           Arg{&group_ratio},
                           Arg{&q_s0},
                           Arg{&q_s2},
                           Arg{&k_s0},
                           Arg{&k_s2},
                           Arg{&v_s0},
                           Arg{&v_s2},
                           Arg{&g_s0},
                           Arg{&g_s2},
                           Arg{&b_s0},
                           Arg{&b_s2},
                           Arg{&o_s0},
                           Arg{&o_s2},
                           Arg{&use_l2}});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_RECURRENT_GATED_DELTA_RULE_DISPATCH_H_
