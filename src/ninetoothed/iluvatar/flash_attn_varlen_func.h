#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "ninetoothed/iluvatar/views.hpp"

namespace infini::ops {

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kIluvatar, 9>
    : public FlashAttnVarlenFunc {
 public:
  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  // Specialized for paged causal prefill (14Q/2KV or 28Q/4KV, head_dim=128, page_size=256); other shapes fall back to native.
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
    const int64_t kv_heads = static_cast<int64_t>(k.size(2));
    const int64_t q_heads = static_cast<int64_t>(q.size(1));
    // Support both TP=2 (14Q/2KV) and TP=1 (28Q/4KV) 7:1 GQA layouts.
    const bool valid_heads =
        (kv_heads == 2 && q_heads == 14) || (kv_heads == 4 && q_heads == 28);
    if (!valid_heads) {
      return false;
    }
    const int64_t q_dense_stride = q_heads * 128;
    const int64_t qkv_packed_stride = (q_heads + 2 * kv_heads) * 128;
    return block_table && !alibi_slopes && causal &&
           window_size == std::vector<int64_t>{-1, -1} && !return_attn_probs &&
           !softmax_lse && !s_dmask && k.shape() == v.shape() &&
           q.size(2) == 128 && k.size(1) == 256 && k.size(3) == 128 &&
           q.stride(2) == 1 && q.stride(1) == 128 &&
           (q.stride(0) == q_dense_stride ||
            q.stride(0) == qkv_packed_stride) &&
           k.IsContiguous() && v.IsContiguous() && out.IsContiguous() &&
           cu_seqlens_q.IsContiguous() && cu_seqlens_k.IsContiguous() &&
           block_table->IsContiguous() &&
           block_table->size(0) + 1 == cu_seqlens_q.size(0) &&
           q.size(0) >= 32 && q.size(0) <= 32768 && max_seqlen_k > 0 &&
           (!softmax_scale ||
            std::abs(*softmax_scale - 1.0 / std::sqrt(128.0)) < 1e-8);
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor> /*alibi_slopes*/,
                  const std::optional<Tensor> block_table,
                  const int64_t /*max_seqlen_q*/,
                  const int64_t /*max_seqlen_k*/, const double /*dropout_p*/,
                  const std::optional<double> /*softmax_scale*/,
                  const bool /*causal*/,
                  const std::vector<int64_t> /*window_size*/,
                  const double /*softcap*/, const bool /*deterministic*/,
                  const bool /*return_attn_probs*/, Tensor out,
                  std::optional<Tensor> /*softmax_lse*/,
                  std::optional<Tensor> /*s_dmask*/) const override {
    using namespace iluvatar_nt;
    const int64_t total = dim(q, 0);
    const int64_t q_heads = dim(q, 1);
    const int64_t kv_heads = dim(k, 2);
    const int64_t batch = dim(*block_table, 0);
    const int64_t pitch = dim(*block_table, 1);
    const int64_t tiles = pitch * 4;
    const int64_t q_pitch = q.stride(0);
    auto ptr = [&](const Tensor& t) -> Arg {
      return {t.data(), {q_heads, total, 128}, {0, 0, 0}};
    };

    const Kernel bf16 = (kv_heads == 2) ? nt_iluvatar_prefill_kv2_bf16
                                        : nt_iluvatar_prefill_kv4_bf16;
    const Kernel fp16 = (kv_heads == 2) ? nt_iluvatar_prefill_kv2_fp16
                                        : nt_iluvatar_prefill_kv4_fp16;
    run(bf16, fp16, q,
        static_cast<uint64_t>(q_heads) * div_up(static_cast<uint64_t>(total), 64),
        stream_,
        {ptr(q), ptr(k), ptr(v), ptr(cu_seqlens_q), ptr(cu_seqlens_k),
         ptr(*block_table), Arg{&batch}, Arg{&pitch}, Arg{&total}, Arg{&tiles},
         Arg{&q_pitch},
         Arg{out.data(), {q_heads, total, 128}, {128, q_heads * 128, 1}}});
  }
};

}  // namespace infini::ops
