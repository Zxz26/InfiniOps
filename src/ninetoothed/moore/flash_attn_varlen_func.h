#pragma once

#include <cmath>
#include <optional>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "ninetoothed/moore/views.hpp"

namespace infini::ops {

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMoore, 9>
    : public FlashAttnVarlenFunc {
 public:
  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  // Specialized for paged causal prefill (28Q/4KV, head_dim=128, page_size=256); other shapes fall back to native.
  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    using namespace moore_nt;
    if (!FlashAttnVarlenFunc::supports(
            q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
            max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
            window_size, softcap, deterministic, return_attn_probs, out,
            softmax_lse, s_dmask)) {
      return false;
    }

    return block_table && !alibi_slopes && causal && dropout_p == 0.0 &&
           softcap == 0.0 && !deterministic &&
           window_size == std::vector<int64_t>{-1, -1} && !return_attn_probs &&
           !softmax_lse && !s_dmask && is_supported_dtype(q.dtype()) &&
           k.shape() == v.shape() && q.size(1) == 28 && q.size(2) == 128 &&
           k.size(1) == 256 && k.size(2) == 4 && k.size(3) == 128 &&
           q.stride(2) == 1 && q.stride(1) == 128 &&
           (q.size(0) == 1 || q.stride(0) >= 3584) && k.IsContiguous() &&
           v.IsContiguous() && out.IsContiguous() &&
           cu_seqlens_q.IsContiguous() && cu_seqlens_k.IsContiguous() &&
           block_table->IsContiguous() &&
           cu_seqlens_q.dtype() == DataType::kInt32 &&
           cu_seqlens_k.dtype() == DataType::kInt32 &&
           block_table->dtype() == DataType::kInt32 &&
           block_table->size(0) + 1 == cu_seqlens_q.size(0) &&
           q.size(0) >= 128 && q.size(0) <= 32768 && max_seqlen_q >= 128 && max_seqlen_k > 0 &&
           max_seqlen_k <= static_cast<int64_t>(block_table->size(1)) * 256 &&
           (!softmax_scale ||
            std::abs(*softmax_scale - 1.0 / std::sqrt(128.0)) < 1e-8);
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<Tensor> block_table,
                  const int64_t max_seqlen_q, const int64_t max_seqlen_k,
                  const double dropout_p,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool deterministic, const bool return_attn_probs,
                  Tensor out, std::optional<Tensor> softmax_lse,
                  std::optional<Tensor> s_dmask) const override {
    using namespace moore_nt;
    using namespace ::ninetoothed::moore;

    const int64_t total = dim(q, 0);
    const int64_t batch = dim(*block_table, 0);
    const int64_t pitch = dim(*block_table, 1);
    // KV tile width is 32 tokens, giving 256 / 32 = 8 tiles per physical page.
    const int64_t max_tiles = pitch * 8;
    const int64_t q_pitch = q.stride(0);

    auto ptr_view = [&](const Tensor& tensor) -> Arg {
      return {tensor.data(), {28, total, 128}, {0, 0, 0}};
    };

    launch_by_dtype(nt_moore_paged_prefill_bf16, nt_moore_paged_prefill_fp16, q,
                    28 * div_up(total, 128), stream_,
                    {ptr_view(q), ptr_view(k), ptr_view(v),
                     ptr_view(cu_seqlens_q), ptr_view(cu_seqlens_k),
                     ptr_view(*block_table), Arg{&batch}, Arg{&pitch},
                     Arg{&total}, Arg{&max_tiles}, Arg{&q_pitch},
                     Arg{out.data(), {28, total, 128}, {128, 3584, 1}}});
  }
};

}  // namespace infini::ops
