#ifndef INFINI_OPS_NINETOOTHED_OPS_CHUNK_GATED_DELTA_RULE_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_CHUNK_GATED_DELTA_RULE_DISPATCH_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "base/chunk_gated_delta_rule.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Backend>
class ChunkGatedDeltaRuleDispatch : public ChunkGatedDeltaRule {
 public:
  using ChunkGatedDeltaRule::ChunkGatedDeltaRule;
  using ChunkGatedDeltaRule::operator();

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state, bool,
                       size_t chunk_size) {
    if (chunk_size != 64 || !cu_seqlens.has_value() ||
        !initial_state_indices.has_value() ||
        !final_state_indices.has_value() || final_state.has_value()) {
      return false;
    }
    if (!all_on_device(Backend::kDevice, q, k, v, g, beta, initial_state,
                       out) ||
        !all_same_dtype(q, k, v, initial_state, out) ||
        g.dtype() != DataType::kFloat32 || beta.dtype() != DataType::kFloat32 ||
        !all_aligned_16(q, k, v, initial_state, out) ||
        !all_i32_contig(*cu_seqlens, *initial_state_indices,
                        *final_state_indices) ||
        cu_seqlens->numel() < 2) {
      return false;
    }
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || out.ndim() != 4 ||
        g.ndim() != 3 || beta.ndim() != 3 || initial_state.ndim() != 4 ||
        q.size(0) != 1 || q.size(3) != 128 || k.size(3) != 128 ||
        v.size(3) != 128 || out.size(3) != 128 ||
        initial_state.size(2) != 128 || initial_state.size(3) != 128 ||
        !initial_state.IsContiguous() || v.size(2) % q.size(2) != 0) {
      return false;
    }
    auto valid_packed_4d = [](const Tensor& t) {
      return t.strides()[3] == 1 && t.strides()[1] % 16 == 0 &&
             t.strides()[2] % 16 == 0;
    };
    return valid_packed_4d(q) && valid_packed_4d(k) && valid_packed_4d(v) &&
           valid_packed_4d(out);
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor>, bool use_qk_l2norm,
                  size_t) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t b_req = static_cast<int64_t>(cu_seqlens->numel()) - 1;
    const int64_t total_tokens = dim(q, 1);
    const int64_t hk = dim(q, 2);
    const int64_t hv = dim(v, 2);
    const int64_t group_ratio = hv / hk;
    const int64_t c_cap = total_tokens / 64 + b_req;
    const int64_t use_l2 = use_qk_l2norm ? 1 : 0;

    const int64_t q_s1 = q.strides()[1];
    const int64_t q_s2 = q.strides()[2];
    const int64_t k_s1 = k.strides()[1];
    const int64_t k_s2 = k.strides()[2];
    const int64_t v_s1 = v.strides()[1];
    const int64_t v_s2 = v.strides()[2];
    const int64_t g_s1 = g.strides()[1];
    const int64_t g_s2 = g.strides()[2];
    const int64_t b_s1 = beta.strides()[1];
    const int64_t b_s2 = beta.strides()[2];
    const int64_t o_s1 = out.strides()[1];
    const int64_t o_s2 = out.strides()[2];

    const std::size_t off_bytes =
        align_up(static_cast<std::size_t>(b_req + 1) * sizeof(int32_t));
    const std::size_t idx_bytes =
        align_up(static_cast<std::size_t>(c_cap) * sizeof(int32_t));
    const std::size_t k_bytes =
        align_up(static_cast<std::size_t>(total_tokens * hk * 128) * 2);
    const std::size_t g_bytes =
        align_up(static_cast<std::size_t>(total_tokens * hv) * sizeof(float));
    const std::size_t wu_bytes =
        align_up(static_cast<std::size_t>(total_tokens * hv * 128) * 2);
    const std::size_t nb = static_cast<std::size_t>(c_cap * hv);
    const std::size_t l_bytes = align_up(nb * 4096 * sizeof(float));
    const std::size_t a_bytes = align_up(nb * 4096 * 2);
    const std::size_t h_bytes = align_up(nb * 128 * 128 * 2);
    const std::size_t shared_bytes =
        h_bytes > (l_bytes + a_bytes) ? h_bytes : (l_bytes + a_bytes);

    const std::size_t total_scratch = off_bytes + 2 * idx_bytes + k_bytes +
                                      g_bytes + 2 * wu_bytes + shared_bytes;
    auto* base =
        static_cast<uint8_t*>(Backend::scratch(stream_, total_scratch));
    std::size_t cur = 0;
    auto next_buf = [&](std::size_t bytes) -> void* {
      void* p = base + cur;
      cur += bytes;
      return p;
    };

    void* chunk_offsets = next_buf(off_bytes);
    void* chunk_req = next_buf(idx_bytes);
    void* chunk_local = next_buf(idx_bytes);
    void* k_buf = next_buf(k_bytes);
    void* g_buf = next_buf(g_bytes);
    void* w_buf = next_buf(wu_bytes);
    void* u_buf = next_buf(wu_bytes);
    auto* h_base = static_cast<uint8_t*>(next_buf(shared_bytes));
    void* l_buf = h_base;
    void* a_buf = h_base + l_bytes;
    void* h_buf = h_base;

    launch_raw<View>(
        Backend::kChunkMeta, 1, stream_,
        {ptr_arg<View>(cu_seqlens->data()), ptr_arg<View>(chunk_offsets),
         ptr_arg<View>(chunk_req), ptr_arg<View>(chunk_local), Arg{&b_req}});

    const uint64_t chunk_grid = static_cast<uint64_t>(nb);
    launch_by_dtype<View>(Backend::kKgramBf16, Backend::kKgramFp16, q,
                          chunk_grid, stream_,
                          {ptr_arg<View>(k.data()),
                           ptr_arg<View>(g.data()),
                           ptr_arg<View>(beta.data()),
                           ptr_arg<View>(cu_seqlens->data()),
                           ptr_arg<View>(chunk_offsets),
                           ptr_arg<View>(chunk_req),
                           ptr_arg<View>(chunk_local),
                           ptr_arg<View>(k_buf),
                           ptr_arg<View>(g_buf),
                           ptr_arg<View>(l_buf),
                           Arg{&b_req},
                           Arg{&hv},
                           Arg{&group_ratio},
                           Arg{&k_s1},
                           Arg{&k_s2},
                           Arg{&g_s1},
                           Arg{&g_s2},
                           Arg{&b_s1},
                           Arg{&b_s2},
                           Arg{&use_l2}});

    launch_by_dtype<View>(
        Backend::kInvWuBf16, Backend::kInvWuFp16, q, chunk_grid, stream_,
        {ptr_arg<View>(l_buf), ptr_arg<View>(k_buf), ptr_arg<View>(v.data()),
         ptr_arg<View>(g_buf), ptr_arg<View>(beta.data()),
         ptr_arg<View>(cu_seqlens->data()), ptr_arg<View>(chunk_offsets),
         ptr_arg<View>(chunk_req), ptr_arg<View>(chunk_local),
         ptr_arg<View>(a_buf), ptr_arg<View>(w_buf), ptr_arg<View>(u_buf),
         Arg{&b_req}, Arg{&hv}, Arg{&group_ratio}, Arg{&v_s1}, Arg{&v_s2},
         Arg{&b_s1}, Arg{&b_s2}});

    const uint64_t state_grid = static_cast<uint64_t>(b_req * hv * 2);
    launch_by_dtype<View>(
        Backend::kStateBf16, Backend::kStateFp16, q, state_grid, stream_,
        {ptr_arg<View>(w_buf), ptr_arg<View>(u_buf), ptr_arg<View>(k_buf),
         ptr_arg<View>(g_buf), ptr_arg<View>(initial_state.data()),
         ptr_arg<View>(cu_seqlens->data()), ptr_arg<View>(chunk_offsets),
         ptr_arg<View>(initial_state_indices->data()),
         ptr_arg<View>(final_state_indices->data()), ptr_arg<View>(h_buf),
         Arg{&hv}, Arg{&group_ratio}});

    launch_by_dtype<View>(
        Backend::kOutBf16, Backend::kOutFp16, q, chunk_grid, stream_,
        {ptr_arg<View>(q.data()), ptr_arg<View>(k_buf), ptr_arg<View>(u_buf),
         ptr_arg<View>(h_buf), ptr_arg<View>(g_buf),
         ptr_arg<View>(cu_seqlens->data()), ptr_arg<View>(chunk_offsets),
         ptr_arg<View>(chunk_req), ptr_arg<View>(chunk_local),
         ptr_arg<View>(out.data()), Arg{&b_req}, Arg{&hv}, Arg{&group_ratio},
         Arg{&q_s1}, Arg{&q_s2}, Arg{&o_s1}, Arg{&o_s2}, Arg{&use_l2}});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_CHUNK_GATED_DELTA_RULE_DISPATCH_H_
