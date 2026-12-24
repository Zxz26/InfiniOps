#ifndef INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_VARLEN_FUNC_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_VARLEN_FUNC_DISPATCH_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::triton_aot {

template <typename Backend>
class FlashAttnVarlenFuncDispatch : public FlashAttnVarlenFunc {
 public:
  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  bool capture_safe() const override { return true; }

  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    if (!FlashAttnVarlenFunc::supports(
            q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
            max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
            window_size, softcap, deterministic, return_attn_probs, out,
            softmax_lse, s_dmask)) {
      return false;
    }

    if (!block_table || alibi_slopes || !causal || dropout_p != 0.0 ||
        softcap != 0.0 || deterministic || return_attn_probs || softmax_lse ||
        s_dmask || window_size != std::vector<int64_t>{-1, -1}) {
      return false;
    }

    if (!all_on_device(Backend::kDevice, q, k, v, cu_seqlens_q, cu_seqlens_k,
                       *block_table, out) ||
        !all_same_dtype(q, k, v, out) || !all_aligned_16(q, k, v, out) ||
        !all_i32_contig(cu_seqlens_q, cu_seqlens_k, *block_table)) {
      return false;
    }

    const int64_t total = dim(q, 0);
    const int64_t num_heads = dim(q, 1);
    const int64_t num_kv_heads = dim(k, 2);
    const int64_t table_pitch = dim(*block_table, 1);
    if (total < 1 || total > 65536 || num_heads < 1 || num_kv_heads < 1 ||
        num_heads % num_kv_heads != 0 || table_pitch < 1 || max_seqlen_k <= 0 ||
        max_seqlen_k > table_pitch * 256 ||
        block_table->size(0) + 1 != cu_seqlens_q.size(0)) {
      return false;
    }

    if (q.size(2) != 256 || k.size(1) != 256 || k.size(3) != 256 ||
        k.shape() != v.shape() || q.stride(2) != 1 || k.stride(3) != 1 ||
        v.stride(3) != 1 || out.stride(2) != 1) {
      return false;
    }

    return q.stride(0) % 16 == 0 && q.stride(1) % 16 == 0 &&
           k.stride(0) % 16 == 0 && k.stride(1) % 16 == 0 &&
           k.stride(2) % 16 == 0 && v.stride(0) % 16 == 0 &&
           v.stride(1) % 16 == 0 && v.stride(2) % 16 == 0 &&
           out.stride(0) % 16 == 0 && out.stride(1) % 16 == 0;
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor>,
                  const std::optional<Tensor> block_table, const int64_t,
                  const int64_t, const double,
                  const std::optional<double> softmax_scale, const bool,
                  const std::vector<int64_t>, const double, const bool,
                  const bool, Tensor out, std::optional<Tensor>,
                  std::optional<Tensor>) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t batch_size = dim(*block_table, 0);
    const int64_t table_pitch = dim(*block_table, 1);
    const int64_t total_tokens = dim(q, 0);
    const int64_t max_tiles = table_pitch * 8;
    const int64_t num_heads = dim(q, 1);
    const int64_t num_kv_heads = dim(k, 2);
    const int64_t q_s0 = q.stride(0);
    const int64_t q_s1 = q.stride(1);
    const int64_t k_s0 = k.stride(0);
    const int64_t k_s1 = k.stride(1);
    const int64_t k_s2 = k.stride(2);
    const int64_t v_s0 = v.stride(0);
    const int64_t v_s1 = v.stride(1);
    const int64_t v_s2 = v.stride(2);
    const int64_t o_s0 = out.stride(0);
    const int64_t o_s1 = out.stride(1);
    const float scale =
        static_cast<float>(softmax_scale.value_or(1.0 / std::sqrt(256.0)));

    const uint64_t grid =
        static_cast<uint64_t>(num_heads) * div_up(total_tokens, 32);

    launch_by_dtype<View>(Backend::kKernelBf16, Backend::kKernelFp16, q, grid,
                          stream_,
                          {ptr_arg<View>(q.data()),
                           ptr_arg<View>(k.data()),
                           ptr_arg<View>(v.data()),
                           ptr_arg<View>(cu_seqlens_q.data()),
                           ptr_arg<View>(cu_seqlens_k.data()),
                           ptr_arg<View>(block_table->data()),
                           ptr_arg<View>(out.data()),
                           Arg{&batch_size},
                           Arg{&table_pitch},
                           Arg{&total_tokens},
                           Arg{&max_tiles},
                           Arg{&num_heads},
                           Arg{&num_kv_heads},
                           Arg{&q_s0},
                           Arg{&q_s1},
                           Arg{&k_s0},
                           Arg{&k_s1},
                           Arg{&k_s2},
                           Arg{&v_s0},
                           Arg{&v_s1},
                           Arg{&v_s2},
                           Arg{&o_s0},
                           Arg{&o_s1},
                           Arg{&scale}});
  }
};

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_VARLEN_FUNC_DISPATCH_H_
