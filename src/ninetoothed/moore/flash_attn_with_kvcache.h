#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "ninetoothed/moore/views.hpp"

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMoore, 9>
    : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;

  static bool supports(const Tensor, Tensor, Tensor,
                       const std::optional<Tensor>, const std::optional<Tensor>,
                       const std::optional<Tensor>, const std::optional<Tensor>,
                       const int64_t, const std::optional<Tensor>,
                       const std::optional<Tensor>, const std::optional<Tensor>,
                       const std::optional<Tensor>, const std::optional<double>,
                       const bool, const std::vector<int64_t>, const double,
                       const bool, const int64_t, const bool, Tensor,
                       std::optional<Tensor>) {
    return false;
  }

  void operator()(const Tensor, Tensor, Tensor, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const int64_t,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<double>, const bool,
                  const std::vector<int64_t>, const double, const bool,
                  const int64_t, const bool, Tensor,
                  std::optional<Tensor>) const override {
    throw std::invalid_argument(
        "moore NineToothed FlashAttnWithKvcache does not support scalar "
        "cache_seqlens");
  }

  // This kernel handles dense vision attention with 16 heads of width 72 and
  // paged decode (28 query heads, four KV heads, `head_dim=128`,
  // `page_size=256` for decode). Other shapes fall back to the native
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
    using namespace moore_nt;
    if (!FlashAttnWithKvcache::supports(
            q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
            cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
            softmax_scale, causal, window_size, softcap, rotary_interleaved,
            num_splits, return_softmax_lse, out, softmax_lse)) {
      return false;
    }

    if (k || v || rotary_cos || rotary_sin || cache_batch_idx ||
        cache_leftpad || alibi_slopes || softcap != 0.0 || num_splits != 0 ||
        return_softmax_lse || softmax_lse ||
        window_size != std::vector<int64_t>{-1, -1} ||
        !is_supported_dtype(q.dtype())) {
      return false;
    }

    // The first path accepts Split-KV paged LLM decode for `B >= 1` when `bound
    // == 0` or `bound >= 32`.
    if (block_table && cache_seqlens) {
      const int64_t bound =
          static_cast<int64_t>(FlashAttnWithKvcacheConfig::BoundFrom(config));
      return causal && q.size(0) >= 1 && q.size(1) == 1 && q.size(2) == 28 &&
             q.size(3) == 128 && k_cache.size(1) == 256 &&
             k_cache.size(2) == 4 && k_cache.size(3) == 128 &&
             k_cache.shape() == v_cache.shape() && q.stride(3) == 1 &&
             q.stride(2) == 128 && (q.size(0) == 1 || q.stride(0) >= 3584) &&
             k_cache.IsContiguous() && v_cache.IsContiguous() &&
             block_table->IsContiguous() && cache_seqlens->IsContiguous() &&
             block_table->dtype() == DataType::kInt32 &&
             cache_seqlens->dtype() == DataType::kInt32 && out.stride(3) == 1 &&
             out.stride(2) == 128 &&
             (out.size(0) == 1 || out.stride(0) == 3584) &&
             ((q.size(0) <= 4 && (bound == 0 || bound >= 64)) ||
              (q.size(0) > 4 &&
               (bound >= 128 || (bound == 0 && block_table->size(1) >= 2)))) &&
             (bound == 0 ||
              static_cast<int64_t>(block_table->size(1)) * 256 >= bound) &&
             (!softmax_scale ||
              std::abs(*softmax_scale - 1.0 / std::sqrt(128.0)) < 1e-8);
    }

    // The second path accepts dense non-causal SigLIP vision attention for `B
    // >= 1` and `S >= 256`, with 16 heads of width 72.
    if (block_table || cache_seqlens || causal) {
      return false;
    }
    return q.shape() == k_cache.shape() && q.shape() == v_cache.shape() &&
           q.shape() == out.shape() && q.size(0) >= 1 && q.size(1) >= 256 &&
           q.size(2) == 16 && q.size(3) == 72 && q.stride(1) == 3456 &&
           k_cache.stride(1) == 3456 && v_cache.stride(1) == 3456 &&
           q.stride(0) == k_cache.stride(0) &&
           q.stride(0) == v_cache.stride(0) && out.stride(1) == 1152 &&
           out.IsContiguous() && has_vision_layout(q) &&
           has_vision_layout(k_cache) && has_vision_layout(v_cache) &&
           has_vision_layout(out) &&
           (!softmax_scale ||
            std::abs(*softmax_scale - 1.0 / std::sqrt(72.0)) < 1e-8);
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor>, const std::optional<double>,
                  const bool, const std::vector<int64_t>, const double,
                  const bool, const int64_t, const bool, Tensor out,
                  std::optional<Tensor>) const override {
    using namespace moore_nt;
    using namespace ::ninetoothed::moore;

    if (block_table) {
      const int64_t batch = dim(q, 0);
      const int64_t bound =
          config_ptr_ ? static_cast<int64_t>(
                            FlashAttnWithKvcacheConfig::BoundFrom(*config_ptr_))
                      : 0;
      // Small batches saturate the 56 MPs with 16 splits. For `B > 4`, four
      // splits match or outperform 16 splits through `L=2048` and use one
      // quarter of the scratch space.
      const bool use_s16 = (batch <= 4) && (bound == 0 || bound >= 512);
      const int64_t split_count = use_s16 ? 16 : 4;
      const int64_t programs = batch * 4 * split_count;
      const int64_t table_pitch = dim(*block_table, 1);
      const int64_t q_pitch = q.stride(0);

      const std::size_t floats_needed =
          static_cast<std::size_t>(programs) * 7 * (128 + 1);
      float* partial = acquire_scratch(stream_, floats_needed);
      float* stats = partial + programs * 7 * 128;

      auto ptr_slot = [&](const Tensor& tensor) -> Arg {
        return {tensor.data(), {programs, 1, 1}, {0, 0, 0}};
      };

      const KernelFn split_bf16 = use_s16 ? nt_moore_decode_split_s16_bf16
                                          : nt_moore_decode_split_s4_bf16;
      const KernelFn split_fp16 = use_s16 ? nt_moore_decode_split_s16_fp16
                                          : nt_moore_decode_split_s4_fp16;
      const KernelFn merge_bf16 = use_s16 ? nt_moore_decode_merge_s16_bf16
                                          : nt_moore_decode_merge_s4_bf16;
      const KernelFn merge_fp16 = use_s16 ? nt_moore_decode_merge_s16_fp16
                                          : nt_moore_decode_merge_s4_fp16;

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
      return;
    }

    const int64_t batch = dim(q, 0);
    const int64_t seq_len = dim(q, 1);
    const int64_t batch_stride = q.stride(0);
    const uint64_t grid =
        static_cast<uint64_t>(batch * 16) * div_up(seq_len, 128);

    auto dense_ptr = [&](const Tensor& tensor) -> Arg {
      return {tensor.data(), {batch, 16, seq_len, 72}, {0, 0, 0, 0}};
    };

    launch_by_dtype(nt_moore_vision_dense_bf16, nt_moore_vision_dense_fp16, q,
                    grid, stream_,
                    {dense_ptr(q), dense_ptr(k_cache), dense_ptr(v_cache),
                     Arg{&seq_len}, Arg{&batch_stride},
                     Arg{out.data(),
                         {batch, 16, seq_len, 72},
                         {out.stride(0), 72, 1152, 1}}});
  }

 private:
  static bool has_vision_layout(const Tensor& tensor) {
    return tensor.stride(2) == 72 && tensor.stride(3) == 1 &&
           moore_nt::is_aligned_16(tensor);
  }
};

}  // namespace infini::ops
