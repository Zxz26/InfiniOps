#ifndef INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_VARLEN_FUNC_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_VARLEN_FUNC_DISPATCH_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Traits>
class FlashAttnVarlenFuncDispatch : public FlashAttnVarlenFunc {
 public:
  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;

  using FlashAttnVarlenFunc::operator();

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

    const int64_t kv_heads = dim(k, 2);
    const int64_t q_heads = dim(q, 1);
    const bool valid_heads =
        (kv_heads == 4 && q_heads == 28) ||
        (Traits::kAllowKv2 && kv_heads == 2 && q_heads == 14);
    if (!valid_heads || !block_table) {
      return false;
    }

    if constexpr (Traits::kStrictChecks) {
      if (dropout_p != 0.0 || softcap != 0.0 || deterministic ||
          !is_bf16_or_fp16(q.dtype()) ||
          !all_i32_contig(cu_seqlens_q, cu_seqlens_k, *block_table) ||
          max_seqlen_k > dim(*block_table, 1) * 256) {
        return false;
      }
    }

    const int64_t q_dense_stride = q_heads * 128;
    const int64_t qkv_packed_stride = (q_heads + 2 * kv_heads) * 128;
    const bool q_stride_ok =
        Traits::kStrictQStride
            ? (q.stride(0) == q_dense_stride ||
               q.stride(0) == qkv_packed_stride)
            : (q.size(0) == 1 || q.stride(0) >= q_dense_stride);

    return !alibi_slopes && causal &&
           window_size == std::vector<int64_t>{-1, -1} && !return_attn_probs &&
           !softmax_lse && !s_dmask && k.shape() == v.shape() &&
           q.size(2) == 128 && k.size(1) == 256 && k.size(3) == 128 &&
           q.stride(2) == 1 && q.stride(1) == 128 && q_stride_ok &&
           all_contiguous(k, v, out, cu_seqlens_q, cu_seqlens_k,
                          *block_table) &&
           block_table->size(0) + 1 == cu_seqlens_q.size(0) &&
           dim(q, 0) >= Traits::kMinTokens && dim(q, 0) <= 32768 &&
           max_seqlen_q >= Traits::kMinMaxSeqlenQ && max_seqlen_k > 0 &&
           (!softmax_scale ||
            std::abs(*softmax_scale - 1.0 / std::sqrt(128.0)) < 1e-8);
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor>,
                  const std::optional<Tensor> block_table, const int64_t,
                  const int64_t, const double, const std::optional<double>,
                  const bool, const std::vector<int64_t>, const double,
                  const bool, const bool, Tensor out, std::optional<Tensor>,
                  std::optional<Tensor>) const override {
    using Arg = TritonArg<typename Traits::View>;

    const int64_t total = dim(q, 0);
    const int64_t q_heads = dim(q, 1);
    const int64_t kv_heads = dim(k, 2);
    const int64_t batch = dim(*block_table, 0);
    const int64_t pitch = dim(*block_table, 1);
    const int64_t max_tiles = pitch * Traits::kTilesPerPage;
    const int64_t q_pitch = q.stride(0);

    auto ptr_view = [&](const Tensor& tensor) -> Arg {
      return {tensor.data(), {q_heads, total, 128}, {0, 0, 0}};
    };

    launch_by_dtype<typename Traits::View>(
        Traits::bf16(kv_heads), Traits::fp16(kv_heads), q,
        static_cast<uint64_t>(q_heads) * div_up(total, Traits::kQTile), stream_,
        {ptr_view(q), ptr_view(k), ptr_view(v), ptr_view(cu_seqlens_q),
         ptr_view(cu_seqlens_k), ptr_view(*block_table), Arg{&batch},
         Arg{&pitch}, Arg{&total}, Arg{&max_tiles}, Arg{&q_pitch},
         Arg{out.data(), {q_heads, total, 128}, {128, q_heads * 128, 1}}});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_VARLEN_FUNC_DISPATCH_H_
