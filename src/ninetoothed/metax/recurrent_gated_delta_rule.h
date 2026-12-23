#pragma once

#include <cstdint>
#include <optional>

#include "base/recurrent_gated_delta_rule.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kMetax, 9>
    : public RecurrentGatedDeltaRule {
 public:
  using RecurrentGatedDeltaRule::RecurrentGatedDeltaRule;

  using RecurrentGatedDeltaRule::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state, bool) {
    using namespace metax_nt;
    if (!initial_state_indices.has_value() ||
        !final_state_indices.has_value() || final_state.has_value()) {
      return false;
    }
    if (q.device().type() != Device::Type::kMetax ||
        q.device() != k.device() || q.device() != v.device() ||
        q.device() != g.device() || q.device() != beta.device() ||
        q.device() != initial_state.device() || q.device() != out.device()) {
      return false;
    }
    if (!is_supported_dtype(q.dtype()) || k.dtype() != q.dtype() ||
        v.dtype() != q.dtype() || initial_state.dtype() != q.dtype() ||
        out.dtype() != q.dtype() || g.dtype() != DataType::kFloat32 ||
        beta.dtype() != DataType::kFloat32) {
      return false;
    }
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || out.ndim() != 4 ||
        g.ndim() != 3 || beta.ndim() != 3 || initial_state.ndim() != 4 ||
        q.size(1) != 1 || q.size(3) != 128 || k.size(3) != 128 ||
        v.size(3) != 128 || out.size(3) != 128 ||
        initial_state.size(2) != 128 || initial_state.size(3) != 128 ||
        !initial_state.IsContiguous()) {
      return false;
    }
    if (q.strides()[3] != 1 || k.strides()[3] != 1 || v.strides()[3] != 1 ||
        out.strides()[3] != 1 || v.size(2) % q.size(2) != 0) {
      return false;
    }
    if (!is_aligned_16(q) || !is_aligned_16(k) || !is_aligned_16(v) ||
        !is_aligned_16(initial_state) || !is_aligned_16(out) ||
        q.strides()[0] % 16 != 0 || q.strides()[2] % 16 != 0 ||
        k.strides()[0] % 16 != 0 || k.strides()[2] % 16 != 0 ||
        v.strides()[0] % 16 != 0 || v.strides()[2] % 16 != 0 ||
        out.strides()[0] % 16 != 0 || out.strides()[2] % 16 != 0) {
      return false;
    }
    return initial_state_indices->dtype() == DataType::kInt32 &&
           initial_state_indices->IsContiguous() &&
           final_state_indices->dtype() == DataType::kInt32 &&
           final_state_indices->IsContiguous();
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor>, bool use_qk_l2norm) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t b_req = dim(q, 0);
    const int64_t hk = dim(q, 2);
    const int64_t hv = dim(v, 2);
    const int64_t group_ratio = hv / hk;
    const int64_t use_l2 = use_qk_l2norm ? 1 : 0;

    const int64_t q_s0 = q.strides()[0], q_s2 = q.strides()[2];
    const int64_t k_s0 = k.strides()[0], k_s2 = k.strides()[2];
    const int64_t v_s0 = v.strides()[0], v_s2 = v.strides()[2];
    const int64_t g_s0 = g.strides()[0], g_s2 = g.strides()[2];
    const int64_t b_s0 = beta.strides()[0], b_s2 = beta.strides()[2];
    const int64_t o_s0 = out.strides()[0], o_s2 = out.strides()[2];

    const uint64_t grid = static_cast<uint64_t>(b_req * hv * 4);
    launch_by_dtype(
        nt_metax_recurrent_gdr_bf16, nt_metax_recurrent_gdr_fp16, q, grid,
        stream_,
        {ptr_arg(q.data()), ptr_arg(k.data()), ptr_arg(v.data()),
         ptr_arg(g.data()), ptr_arg(beta.data()), ptr_arg(initial_state.data()),
         ptr_arg(initial_state_indices->data()),
         ptr_arg(final_state_indices->data()), ptr_arg(out.data()), Arg{&hv},
         Arg{&group_ratio}, Arg{&q_s0}, Arg{&q_s2}, Arg{&k_s0}, Arg{&k_s2},
         Arg{&v_s0}, Arg{&v_s2}, Arg{&g_s0}, Arg{&g_s2}, Arg{&b_s0}, Arg{&b_s2},
         Arg{&o_s0}, Arg{&o_s2}, Arg{&use_l2}});
  }
};

}  // namespace infini::ops
