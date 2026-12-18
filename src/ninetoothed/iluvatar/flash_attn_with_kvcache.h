#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "ninetoothed/iluvatar/views.hpp"

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kIluvatar, 9>
    : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;

  static bool supports(const Tensor /*q*/, Tensor /*k_cache*/,
                       Tensor /*v_cache*/, const std::optional<Tensor> /*k*/,
                       const std::optional<Tensor> /*v*/,
                       const std::optional<Tensor> /*rotary_cos*/,
                       const std::optional<Tensor> /*rotary_sin*/,
                       const int64_t /*cache_seqlens*/,
                       const std::optional<Tensor> /*cache_batch_idx*/,
                       const std::optional<Tensor> /*cache_leftpad*/,
                       const std::optional<Tensor> /*block_table*/,
                       const std::optional<Tensor> /*alibi_slopes*/,
                       const std::optional<double> /*softmax_scale*/,
                       const bool /*causal*/,
                       const std::vector<int64_t> /*window_size*/,
                       const double /*softcap*/,
                       const bool /*rotary_interleaved*/,
                       const int64_t /*num_splits*/,
                       const bool /*return_softmax_lse*/, Tensor /*out*/,
                       std::optional<Tensor> /*softmax_lse*/) {
    return false;
  }

  void operator()(const Tensor /*q*/, Tensor /*k_cache*/, Tensor /*v_cache*/,
                  const std::optional<Tensor> /*k*/,
                  const std::optional<Tensor> /*v*/,
                  const std::optional<Tensor> /*rotary_cos*/,
                  const std::optional<Tensor> /*rotary_sin*/,
                  const int64_t /*cache_seqlens*/,
                  const std::optional<Tensor> /*cache_batch_idx*/,
                  const std::optional<Tensor> /*cache_leftpad*/,
                  const std::optional<Tensor> /*block_table*/,
                  const std::optional<Tensor> /*alibi_slopes*/,
                  const std::optional<double> /*softmax_scale*/,
                  const bool /*causal*/,
                  const std::vector<int64_t> /*window_size*/,
                  const double /*softcap*/, const bool /*rotary_interleaved*/,
                  const int64_t /*num_splits*/,
                  const bool /*return_softmax_lse*/, Tensor /*out*/,
                  std::optional<Tensor> /*softmax_lse*/) const override {
    throw std::invalid_argument(
        "iluvatar FlashAttnWithKvcache requires tensor or absent cache_seqlens");
  }

  // Specialized for dense vision FA (16H x 72D) and paged decode (14Q/2KV or 28Q/4KV, head_dim=128, page_size=256); other shapes fall back to native.
  static bool supports(const Config& config, const Tensor q, Tensor k_cache,
                       Tensor v_cache, const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const std::optional<Tensor> cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    using namespace iluvatar_nt;
    if (!FlashAttnWithKvcache::supports(
            q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
            cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
            softmax_scale, causal, window_size, softcap, rotary_interleaved,
            num_splits, return_softmax_lse, out, softmax_lse)) {
      return false;
    }

    // 1. Paged causal GQA decode (TP=2 14Q/2KV and TP=1 28Q/4KV, arbitrary B>=1).
    if (block_table && cache_seqlens) {
      const auto bound = FlashAttnWithKvcacheConfig::BoundFrom(config);
      const int64_t kv_heads = dim(k_cache, 2);
      const int64_t q_heads = dim(q, 2);
      const bool valid_heads =
          (kv_heads == 2 && q_heads == 14) || (kv_heads == 4 && q_heads == 28);
      if (!valid_heads) {
        return false;
      }
      const int64_t q_dense_stride = q_heads * 128;
      // Accept unbound eager decode (bound == 0) or explicit bound >= 32.
      return q.size(0) >= 1 && q.size(1) == 1 && q.size(3) == 128 &&
             k_cache.size(1) == 256 && k_cache.size(3) == 128 &&
             k_cache.shape() == v_cache.shape() && q.stride(3) == 1 &&
             q.stride(2) == 128 &&
             (q.size(0) == 1 || q.stride(0) >= q_dense_stride) &&
             k_cache.IsContiguous() && v_cache.IsContiguous() &&
             block_table->IsContiguous() && cache_seqlens->IsContiguous() &&
             out.stride(3) == 1 && out.stride(2) == 128 &&
             (out.size(0) == 1 || out.stride(0) == q_dense_stride) &&
             (bound == 0 || bound >= 32) && causal && !k && !v && !rotary_cos &&
             !rotary_sin && !cache_batch_idx && !cache_leftpad &&
             !alibi_slopes && window_size == std::vector<int64_t>{-1, -1} &&
             softcap == 0 && num_splits == 0 && !return_softmax_lse &&
             !softmax_lse &&
             (!softmax_scale ||
              std::abs(*softmax_scale - 1.0 / std::sqrt(128.0)) < 1e-8);
    }

    // 2. Dense non-causal SigLIP vision attention (16 heads x 72 head_dim).
    return !causal && !k && !v && !rotary_cos && !rotary_sin &&
           !cache_seqlens && !cache_batch_idx && !cache_leftpad &&
           !block_table && !alibi_slopes &&
           window_size == std::vector<int64_t>{-1, -1} && softcap == 0 &&
           num_splits == 0 && !return_softmax_lse && !softmax_lse &&
           q.shape() == k_cache.shape() && q.shape() == v_cache.shape() &&
           q.shape() == out.shape() && q.size(2) == 16 && q.size(3) == 72 &&
           q.size(0) >= 1 && q.size(1) >= 256 && q.stride(1) == 3456 &&
           k_cache.stride(1) == 3456 && v_cache.stride(1) == 3456 &&
           out.stride(1) == 1152 &&
           (!softmax_scale ||
            std::abs(*softmax_scale - 1.0 / std::sqrt(72.0)) < 1e-8) &&
           (q.dtype() == DataType::kFloat16 ||
            q.dtype() == DataType::kBFloat16) &&
           vision_aligned(q) && vision_aligned(k_cache) &&
           vision_aligned(v_cache) && vision_aligned(out);
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> /*k*/,
                  const std::optional<Tensor> /*v*/,
                  const std::optional<Tensor> /*rotary_cos*/,
                  const std::optional<Tensor> /*rotary_sin*/,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor> /*cache_batch_idx*/,
                  const std::optional<Tensor> /*cache_leftpad*/,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> /*alibi_slopes*/,
                  const std::optional<double> /*softmax_scale*/,
                  const bool /*causal*/,
                  const std::vector<int64_t> /*window_size*/,
                  const double /*softcap*/, const bool /*rotary_interleaved*/,
                  const int64_t /*num_splits*/,
                  const bool /*return_softmax_lse*/, Tensor out,
                  std::optional<Tensor> /*softmax_lse*/) const override {
    using namespace iluvatar_nt;
    if (block_table) {
      const int64_t b = dim(q, 0);
      const int64_t q_heads = dim(q, 2);
      const int64_t kv_heads = dim(k_cache, 2);
      // Small batches saturate BI-V150's 16 CUs with 16 splits; B > 4 prefers 4 splits.
      const int64_t splits = (b <= 4) ? 16 : 4;
      const int64_t programs = b * kv_heads * splits;
      const int64_t pitch = dim(*block_table, 1);
      const int64_t q_pitch = q.stride(0);

      const size_t floats_needed =
          static_cast<size_t>(programs) * 7 * (128 + 1);
      float* partial = acquire_scratch(stream_, floats_needed);
      float* stats = partial + programs * 7 * 128;

      auto input = [&](const Tensor& t) -> Arg {
        return {t.data(), {programs, 1, 1}, {0, 0, 0}};
      };
      Kernel split_bf16 = nullptr;
      Kernel split_fp16 = nullptr;
      if (kv_heads == 2 && splits == 4) {
        split_bf16 = nt_iluvatar_decode_split_kv2_s4_bf16;
        split_fp16 = nt_iluvatar_decode_split_kv2_s4_fp16;
      } else if (kv_heads == 2) {
        split_bf16 = nt_iluvatar_decode_split_kv2_s16_bf16;
        split_fp16 = nt_iluvatar_decode_split_kv2_s16_fp16;
      } else if (splits == 4) {
        split_bf16 = nt_iluvatar_decode_split_kv4_s4_bf16;
        split_fp16 = nt_iluvatar_decode_split_kv4_s4_fp16;
      } else {
        split_bf16 = nt_iluvatar_decode_split_kv4_s16_bf16;
        split_fp16 = nt_iluvatar_decode_split_kv4_s16_fp16;
      }

      run(split_bf16, split_fp16, q, static_cast<uint64_t>(programs), stream_,
          {input(q), input(k_cache), input(v_cache), input(*block_table),
           input(*cache_seqlens), Arg{&pitch}, Arg{&q_pitch},
           Arg{partial, {programs, 7, 128}, {896, 128, 1}},
           Arg{stats, {programs, 7, 1}, {7, 1, 1}}});

      const Kernel merge_bf16 = (splits == 4)
                                    ? nt_iluvatar_decode_merge_s4_bf16
                                    : nt_iluvatar_decode_merge_s16_bf16;
      const Kernel merge_fp16 = (splits == 4)
                                    ? nt_iluvatar_decode_merge_s4_fp16
                                    : nt_iluvatar_decode_merge_s16_fp16;
      run(merge_bf16, merge_fp16, q, static_cast<uint64_t>(b * q_heads),
          stream_,
          {Arg{partial, {b * q_heads, 128}, {0, 0}},
           Arg{stats, {b * q_heads, 128}, {0, 0}},
           Arg{out.data(), {b * q_heads, 128}, {128, 1}}});
      return;
    }

    const int64_t n = dim(q, 1);
    run(nt_iluvatar_vision_bf16, nt_iluvatar_vision_fp16, q,
        static_cast<uint64_t>(dim(q, 0)) * 16 *
            div_up(static_cast<uint64_t>(n), 64),
        stream_,
        {vision_view(q), vision_view(k_cache), vision_view(v_cache), Arg{&n},
         vision_view(out)});
  }

 private:
  static bool vision_aligned(const Tensor& t) {
    return t.stride(2) == 72 && t.stride(3) == 1 &&
           iluvatar_nt::is_aligned_16(t);
  }

  static iluvatar_nt::Arg vision_view(const Tensor& t) {
    using namespace iluvatar_nt;
    return {t.data(),
            {dim(t, 0), dim(t, 2), dim(t, 1), dim(t, 3)},
            {t.stride(0), t.stride(2), t.stride(1), 1}};
  }
};

}  // namespace infini::ops
