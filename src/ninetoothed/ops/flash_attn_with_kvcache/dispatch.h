#ifndef INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_WITH_KVCACHE_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_WITH_KVCACHE_DISPATCH_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::triton_aot {

template <typename Backend>
class FlashAttnWithKvcacheDispatch : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;

  bool capture_safe() const override { return true; }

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
        "NineToothed FlashAttnWithKvcache does not support scalar "
        "cache_seqlens");
  }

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
        window_size != std::vector<int64_t>{-1, -1}) {
      return false;
    }

    if (!all_on_device(Backend::kDevice, q, k_cache, v_cache, out) ||
        !all_same_dtype(q, k_cache, v_cache, out) ||
        !all_aligned_16(q, k_cache, v_cache, out) ||
        k_cache.shape() != v_cache.shape()) {
      return false;
    }

    // Mode 1: Non-paged non-causal dense attention (e.g. vision head_dim=72).
    if constexpr (Backend::kEnableVisionHd72) {
      if (!block_table && !cache_seqlens && !causal) {
        const int64_t head_dim = dim(q, 3);
        const int64_t num_heads = dim(q, 2);
        const int64_t num_kv_heads = dim(k_cache, 2);
        if (q.size(0) != k_cache.size(0) || head_dim < 8 || head_dim > 128 ||
            head_dim % 8 != 0 || num_heads < 1 || num_kv_heads < 1 ||
            num_heads % num_kv_heads != 0) {
          return false;
        }
        return q.stride(3) == 1 && k_cache.stride(3) == 1 &&
               v_cache.stride(3) == 1 && out.stride(3) == 1 &&
               q.stride(0) >= 0 && q.stride(1) >= 0 && q.stride(2) >= 0 &&
               k_cache.stride(0) >= 0 && k_cache.stride(1) >= 0 &&
               k_cache.stride(2) >= 0 && v_cache.stride(0) >= 0 &&
               v_cache.stride(1) >= 0 && v_cache.stride(2) >= 0 &&
               out.stride(0) >= 0 && out.stride(1) >= 0 && out.stride(2) >= 0;
      }
    }

    // Mode 2: Paged causal decode with head_dim=256 and page_size=256.
    if (!block_table || !cache_seqlens || !causal) {
      return false;
    }
    if (!all_on_device(Backend::kDevice, q, *block_table, *cache_seqlens) ||
        !all_i32_contig(*block_table, *cache_seqlens)) {
      return false;
    }

    const int64_t batch = dim(q, 0);
    const int64_t num_heads = dim(q, 2);
    const int64_t num_kv_heads = dim(k_cache, 2);
    const int64_t table_pitch = dim(*block_table, 1);
    if (batch < 1 || q.size(1) != 1 || q.size(3) != 256 ||
        k_cache.size(1) != 256 || k_cache.size(3) != 256 || num_heads < 1 ||
        num_kv_heads < 1 || num_heads % num_kv_heads != 0 || table_pitch < 1) {
      return false;
    }

    const int64_t group_ratio = num_heads / num_kv_heads;
    if (group_ratio < 1 || group_ratio > 16) {
      return false;
    }

    const int64_t bound =
        static_cast<int64_t>(FlashAttnWithKvcacheConfig::BoundFrom(config));
    if (bound != 0 && table_pitch * 256 < bound) {
      return false;
    }

    return q.stride(3) == 1 && k_cache.stride(3) == 1 &&
           v_cache.stride(3) == 1 && out.stride(3) == 1 &&
           q.stride(0) % 16 == 0 && q.stride(2) % 16 == 0 &&
           k_cache.stride(0) % 16 == 0 && k_cache.stride(1) % 16 == 0 &&
           k_cache.stride(2) % 16 == 0 && v_cache.stride(0) % 16 == 0 &&
           v_cache.stride(1) % 16 == 0 && v_cache.stride(2) % 16 == 0 &&
           out.stride(0) % 16 == 0 && out.stride(2) % 16 == 0;
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor>,
                  const std::optional<double> softmax_scale, const bool,
                  const std::vector<int64_t>, const double, const bool,
                  const int64_t, const bool, Tensor out,
                  std::optional<Tensor>) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    if constexpr (Backend::kEnableVisionHd72) {
      if (!block_table) {
        const int64_t batch = dim(q, 0);
        const int64_t sq = dim(q, 1);
        const int64_t sk = dim(k_cache, 1);
        const int64_t num_heads = dim(q, 2);
        const int64_t num_kv_heads = dim(k_cache, 2);
        const int64_t head_dim = dim(q, 3);
        const int64_t q_s0 = q.stride(0);
        const int64_t q_s1 = q.stride(1);
        const int64_t q_s2 = q.stride(2);
        const int64_t k_s0 = k_cache.stride(0);
        const int64_t k_s1 = k_cache.stride(1);
        const int64_t k_s2 = k_cache.stride(2);
        const int64_t v_s0 = v_cache.stride(0);
        const int64_t v_s1 = v_cache.stride(1);
        const int64_t v_s2 = v_cache.stride(2);
        const int64_t o_s0 = out.stride(0);
        const int64_t o_s1 = out.stride(1);
        const int64_t o_s2 = out.stride(2);
        const float scale = static_cast<float>(softmax_scale.value_or(
            1.0 / std::sqrt(static_cast<double>(head_dim))));
        const uint64_t grid =
            static_cast<uint64_t>(batch * num_heads) * div_up(sq, 32);
        launch_by_dtype<View>(Backend::kVisionHd128Bf16,
                              Backend::kVisionHd128Fp16, q, grid, stream_,
                              {ptr_arg<View>(q.data()),
                               ptr_arg<View>(k_cache.data()),
                               ptr_arg<View>(v_cache.data()),
                               ptr_arg<View>(out.data()),
                               Arg{&sq},
                               Arg{&sk},
                               Arg{&num_heads},
                               Arg{&num_kv_heads},
                               Arg{&head_dim},
                               Arg{&q_s0},
                               Arg{&q_s1},
                               Arg{&q_s2},
                               Arg{&k_s0},
                               Arg{&k_s1},
                               Arg{&k_s2},
                               Arg{&v_s0},
                               Arg{&v_s1},
                               Arg{&v_s2},
                               Arg{&o_s0},
                               Arg{&o_s1},
                               Arg{&o_s2},
                               Arg{&scale}});
        return;
      }
    }

    const int64_t batch = dim(q, 0);
    const int64_t num_heads = dim(q, 2);
    const int64_t num_kv_heads = dim(k_cache, 2);
    const int64_t group_ratio = num_heads / num_kv_heads;
    const int64_t table_pitch = dim(*block_table, 1);
    const int64_t bound =
        config_ptr_ ? static_cast<int64_t>(
                          FlashAttnWithKvcacheConfig::BoundFrom(*config_ptr_))
                    : 0;
    const int64_t split_count = Backend::split_count(batch, bound, table_pitch);
    const int64_t programs = batch * num_kv_heads * split_count;

    const std::size_t partial_bytes =
        align_up(static_cast<std::size_t>(programs) *
                 static_cast<std::size_t>(group_ratio) * 256 * sizeof(float));
    const std::size_t lse_bytes =
        align_up(static_cast<std::size_t>(programs) *
                 static_cast<std::size_t>(group_ratio) * sizeof(float));
    auto* base = static_cast<uint8_t*>(
        Backend::scratch(stream_, partial_bytes + lse_bytes));
    auto* partial = reinterpret_cast<float*>(base);
    auto* lse = reinterpret_cast<float*>(base + partial_bytes);

    const int64_t q_s0 = q.stride(0);
    const int64_t q_s2 = q.stride(2);
    const int64_t k_s0 = k_cache.stride(0);
    const int64_t k_s1 = k_cache.stride(1);
    const int64_t k_s2 = k_cache.stride(2);
    const int64_t v_s0 = v_cache.stride(0);
    const int64_t v_s1 = v_cache.stride(1);
    const int64_t v_s2 = v_cache.stride(2);
    const int64_t o_s0 = out.stride(0);
    const int64_t o_s2 = out.stride(2);
    const float scale =
        static_cast<float>(softmax_scale.value_or(1.0 / std::sqrt(256.0)));

    auto split_bf16 = Backend::kSplit4Bf16;
    auto split_fp16 = Backend::kSplit4Fp16;
    auto merge_bf16 = Backend::kMerge4Bf16;
    auto merge_fp16 = Backend::kMerge4Fp16;
    if (split_count == 16) {
      split_bf16 = Backend::kSplit16Bf16;
      split_fp16 = Backend::kSplit16Fp16;
      merge_bf16 = Backend::kMerge16Bf16;
      merge_fp16 = Backend::kMerge16Fp16;
    } else if (split_count == 8) {
      split_bf16 = Backend::kSplit8Bf16;
      split_fp16 = Backend::kSplit8Fp16;
      merge_bf16 = Backend::kMerge8Bf16;
      merge_fp16 = Backend::kMerge8Fp16;
    }

    launch_by_dtype<View>(
        split_bf16, split_fp16, q, static_cast<uint64_t>(programs), stream_,
        {ptr_arg<View>(q.data()), ptr_arg<View>(k_cache.data()),
         ptr_arg<View>(v_cache.data()), ptr_arg<View>(block_table->data()),
         ptr_arg<View>(cache_seqlens->data()), ptr_arg<View>(partial),
         ptr_arg<View>(lse), Arg{&table_pitch}, Arg{&num_heads},
         Arg{&num_kv_heads}, Arg{&q_s0}, Arg{&q_s2}, Arg{&k_s0}, Arg{&k_s1},
         Arg{&k_s2}, Arg{&v_s0}, Arg{&v_s1}, Arg{&v_s2}, Arg{&scale}});

    launch_by_dtype<View>(
        merge_bf16, merge_fp16, q, static_cast<uint64_t>(batch * num_heads),
        stream_,
        {ptr_arg<View>(partial), ptr_arg<View>(lse), ptr_arg<View>(out.data()),
         Arg{&num_heads}, Arg{&num_kv_heads}, Arg{&o_s0}, Arg{&o_s2}});
  }
};

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_WITH_KVCACHE_DISPATCH_H_
