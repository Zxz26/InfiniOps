#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "ninetoothed/hygon/views.hpp"

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kHygon, 9>
    : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;

  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const int64_t cache_seqlens,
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
    return false;
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const int64_t cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    throw std::invalid_argument(
        "hygon NineToothed FlashAttnWithKvcache does not support scalar "
        "cache_seqlens");
  }

  // This kernel handles paged causal decode (28 query heads, four KV heads,
  // `head_dim=128`, `page_size=256`). Other shapes fall back to the native
  // implementation.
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
    using namespace hygon_nt;
    if (!FlashAttnWithKvcache::supports(
            q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
            cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
            softmax_scale, causal, window_size, softcap, rotary_interleaved,
            num_splits, return_softmax_lse, out, softmax_lse)) {
      return false;
    }

    // Restrict this kernel to paged causal decode so dense vision attention
    // reaches slot 16.
    if (!block_table || !cache_seqlens || !causal || k || v || rotary_cos ||
        rotary_sin || cache_batch_idx || cache_leftpad || alibi_slopes ||
        softcap != 0.0 || num_splits != 0 || return_softmax_lse ||
        softmax_lse || window_size != std::vector<int64_t>{-1, -1} ||
        !is_supported_dtype(q.dtype())) {
      return false;
    }

    const int64_t bound = FlashAttnWithKvcacheConfig::BoundFrom(config);
    return q.size(0) >= 1 && q.size(1) == 1 && q.size(2) == 28 &&
           q.size(3) == 128 && k_cache.size(1) == 256 && k_cache.size(2) == 4 &&
           k_cache.size(3) == 128 && k_cache.shape() == v_cache.shape() &&
           q.stride(3) == 1 && q.stride(2) == 128 &&
           (q.size(0) == 1 || q.stride(0) >= 3584) && out.stride(3) == 1 &&
           out.stride(2) == 128 &&
           (out.size(0) == 1 || out.stride(0) == 3584) &&
           k_cache.IsContiguous() && v_cache.IsContiguous() &&
           block_table->IsContiguous() && cache_seqlens->IsContiguous() &&
           block_table->dtype() == DataType::kInt32 &&
           cache_seqlens->dtype() == DataType::kInt32 && is_aligned_16(q) &&
           is_aligned_16(k_cache) && is_aligned_16(v_cache) &&
           is_aligned_16(out) &&
           (bound == 0 ||
            static_cast<int64_t>(block_table->size(1)) * 256 >= bound) &&
           (!softmax_scale ||
            std::abs(*softmax_scale - 1.0 / std::sqrt(128.0)) < 1e-8);
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    using namespace hygon_nt;
    using namespace ::ninetoothed::hygon;

    const int64_t batch = dim(q, 0);
    const int64_t table_pitch = dim(*block_table, 1);
    const int64_t bound =
        config_ptr_ ? FlashAttnWithKvcacheConfig::BoundFrom(*config_ptr_) : 0;
    const int64_t s16_bound = (batch >= 8) ? 512 : 256;
    const int64_t s16_pitch = (batch >= 8) ? 2 : 1;
    const bool use_s16 =
        (bound > 0) ? (bound > s16_bound) : (table_pitch > s16_pitch);
    const int64_t split_count = use_s16 ? 16 : 4;
    const int64_t programs = batch * 4 * split_count;
    const int64_t q_pitch = q.stride(0);

    // Each split program stores 128 partial values and one log-sum-exp value
    // per query head, with seven query heads per KV group.
    const std::size_t needed_floats =
        static_cast<std::size_t>(programs) * 7 * 129;
    float* partial = paged_decode_scratch(stream_, needed_floats);
    float* stats = partial + programs * 7 * 128;

    auto ptr_slot = [&](const Tensor& tensor) -> Arg {
      return {tensor.data(), {programs, 1, 1}, {0, 0, 0}};
    };

    const KernelFn split_bf16 = use_s16 ? nt_hygon_decode_split_s16_bf16
                                        : nt_hygon_decode_split_s4_bf16;
    const KernelFn split_fp16 = use_s16 ? nt_hygon_decode_split_s16_fp16
                                        : nt_hygon_decode_split_s4_fp16;
    const KernelFn merge_bf16 = use_s16 ? nt_hygon_decode_merge_s16_bf16
                                        : nt_hygon_decode_merge_s4_bf16;
    const KernelFn merge_fp16 = use_s16 ? nt_hygon_decode_merge_s16_fp16
                                        : nt_hygon_decode_merge_s4_fp16;

    launch_by_dtype(
        split_bf16, split_fp16, q, static_cast<uint64_t>(programs), stream_,
        {ptr_slot(q), ptr_slot(k_cache), ptr_slot(v_cache),
         ptr_slot(*block_table), ptr_slot(*cache_seqlens), Arg{&table_pitch},
         Arg{&q_pitch}, Arg{partial, {programs, 7, 128}, {896, 128, 1}},
         Arg{stats, {programs, 7, 1}, {7, 1, 1}}});

    launch_by_dtype(merge_bf16, merge_fp16, q,
                    static_cast<uint64_t>(batch * 28), stream_,
                    {Arg{partial, {batch * 28, 128}, {0, 0}},
                     Arg{stats, {batch * 28, 128}, {0, 0}},
                     Arg{out.data(), {batch * 28, 128}, {128, 1}}});
  }
};

}  // namespace infini::ops
