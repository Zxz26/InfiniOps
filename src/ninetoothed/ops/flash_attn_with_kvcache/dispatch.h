#ifndef INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_WITH_KVCACHE_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_WITH_KVCACHE_DISPATCH_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

enum class VisionAttnMode {
  kNone,
  kDeclarative64,
  kWmma128,
};

template <typename Traits>
class FlashAttnWithKvcacheDispatch : public FlashAttnWithKvcache {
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
        std::string(Traits::kName) +
        " NineToothed FlashAttnWithKvcache does not support scalar "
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
        window_size != std::vector<int64_t>{-1, -1} ||
        !is_bf16_or_fp16(q.dtype())) {
      return false;
    }

    if (block_table && cache_seqlens) {
      if (!causal) {
        return false;
      }
      const int64_t kv_heads = dim(k_cache, 2);
      const int64_t q_heads = dim(q, 2);
      const bool valid_heads =
          (kv_heads == 4 && q_heads == 28) ||
          (Traits::kAllowKv2 && kv_heads == 2 && q_heads == 14);
      if (!valid_heads) {
        return false;
      }
      const int64_t q_dense_stride = q_heads * 128;
      const int64_t batch = dim(q, 0);
      const int64_t table_pitch = dim(*block_table, 1);
      const int64_t bound =
          static_cast<int64_t>(FlashAttnWithKvcacheConfig::BoundFrom(config));

      if constexpr (Traits::kCheckDecodeAligned16) {
        if (!all_aligned_16(q, k_cache, v_cache, out)) {
          return false;
        }
      }
      if constexpr (Traits::kCheckDecodeInt32) {
        if (block_table->dtype() != DataType::kInt32 ||
            cache_seqlens->dtype() != DataType::kInt32) {
          return false;
        }
      }
      if constexpr (Traits::kCheckBoundFitsTable) {
        if (bound != 0 && table_pitch * 256 < bound) {
          return false;
        }
      }

      return batch >= 1 && q.size(1) == 1 && q.size(3) == 128 &&
             k_cache.size(1) == 256 && k_cache.size(3) == 128 &&
             k_cache.shape() == v_cache.shape() && q.stride(3) == 1 &&
             q.stride(2) == 128 &&
             (batch == 1 || q.stride(0) >= q_dense_stride) &&
             out.stride(3) == 1 && out.stride(2) == 128 &&
             (out.size(0) == 1 || out.stride(0) == q_dense_stride) &&
             all_contiguous(k_cache, v_cache, *block_table, *cache_seqlens) &&
             Traits::decode_bound_ok(batch, bound, table_pitch) &&
             (!softmax_scale ||
              std::abs(*softmax_scale - 1.0 / std::sqrt(128.0)) < 1e-8);
    }

    if constexpr (Traits::kVisionMode == VisionAttnMode::kNone) {
      return false;
    } else {
      if (block_table || cache_seqlens || causal) {
        return false;
      }
      const bool base_ok =
          q.shape() == k_cache.shape() && q.shape() == v_cache.shape() &&
          q.shape() == out.shape() && q.size(0) >= 1 && q.size(1) >= 256 &&
          q.size(2) == 16 && q.size(3) == 72 && q.stride(1) == 3456 &&
          k_cache.stride(1) == 3456 && v_cache.stride(1) == 3456 &&
          out.stride(1) == 1152 && has_vision_layout(q) &&
          has_vision_layout(k_cache) && has_vision_layout(v_cache) &&
          has_vision_layout(out) &&
          (!softmax_scale ||
           std::abs(*softmax_scale - 1.0 / std::sqrt(72.0)) < 1e-8);
      if constexpr (Traits::kVisionMode == VisionAttnMode::kWmma128) {
        return base_ok && q.stride(0) == k_cache.stride(0) &&
               q.stride(0) == v_cache.stride(0) && out.IsContiguous();
      } else {
        return base_ok;
      }
    }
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
    using Arg = TritonArg<typename Traits::View>;

    if (block_table) {
      const int64_t batch = dim(q, 0);
      const int64_t q_heads = dim(q, 2);
      const int64_t kv_heads = dim(k_cache, 2);
      const int64_t table_pitch = dim(*block_table, 1);
      const int64_t bound =
          config_ptr_ ? static_cast<int64_t>(
                            FlashAttnWithKvcacheConfig::BoundFrom(*config_ptr_))
                      : 0;
      const bool use_s16 = Traits::use_s16(batch, bound, table_pitch);
      const int64_t split_count = use_s16 ? 16 : 4;
      const int64_t programs = batch * kv_heads * split_count;
      const int64_t q_pitch = q.stride(0);

      const std::size_t needed_floats =
          static_cast<std::size_t>(programs) * 7 * 129;
      float* partial = Traits::scratch(stream_, needed_floats);
      float* stats = partial + programs * 7 * 128;

      auto ptr_slot = [&](const Tensor& tensor) -> Arg {
        return {tensor.data(), {programs, 1, 1}, {0, 0, 0}};
      };

      launch_by_dtype<typename Traits::View>(
          Traits::split_bf16(kv_heads, use_s16),
          Traits::split_fp16(kv_heads, use_s16), q,
          static_cast<uint64_t>(programs), stream_,
          {ptr_slot(q), ptr_slot(k_cache), ptr_slot(v_cache),
           ptr_slot(*block_table), ptr_slot(*cache_seqlens), Arg{&table_pitch},
           Arg{&q_pitch}, Arg{partial, {programs, 7, 128}, {896, 128, 1}},
           Arg{stats, {programs, 7, 1}, {7, 1, 1}}});

      launch_by_dtype<typename Traits::View>(
          Traits::merge_bf16(use_s16), Traits::merge_fp16(use_s16), q,
          static_cast<uint64_t>(batch * q_heads), stream_,
          {Arg{partial, {batch * q_heads, 128}, {0, 0}},
           Arg{stats, {batch * q_heads, 128}, {0, 0}},
           Arg{out.data(), {batch * q_heads, 128}, {128, 1}}});
      return;
    }

    if constexpr (Traits::kVisionMode == VisionAttnMode::kDeclarative64) {
      const int64_t seq_len = dim(q, 1);
      const uint64_t grid =
          static_cast<uint64_t>(dim(q, 0)) * 16 * div_up(seq_len, 64);
      auto vision_view = [](const Tensor& t) -> Arg {
        return {t.data(),
                {dim(t, 0), dim(t, 2), dim(t, 1), dim(t, 3)},
                {t.stride(0), t.stride(2), t.stride(1), 1}};
      };
      launch_by_dtype<typename Traits::View>(
          Traits::vision_bf16(), Traits::vision_fp16(), q, grid, stream_,
          {vision_view(q), vision_view(k_cache), vision_view(v_cache),
           Arg{&seq_len}, vision_view(out)});
    } else if constexpr (Traits::kVisionMode == VisionAttnMode::kWmma128) {
      const int64_t batch = dim(q, 0);
      const int64_t seq_len = dim(q, 1);
      const int64_t batch_stride = q.stride(0);
      const uint64_t grid =
          static_cast<uint64_t>(batch * 16) * div_up(seq_len, 128);
      auto dense_ptr = [&](const Tensor& tensor) -> Arg {
        return {tensor.data(), {batch, 16, seq_len, 72}, {0, 0, 0, 0}};
      };
      launch_by_dtype<typename Traits::View>(
          Traits::vision_bf16(), Traits::vision_fp16(), q, grid, stream_,
          {dense_ptr(q), dense_ptr(k_cache), dense_ptr(v_cache), Arg{&seq_len},
           Arg{&batch_stride},
           Arg{out.data(),
               {batch, 16, seq_len, 72},
               {out.stride(0), 72, 1152, 1}}});
    }
  }

 private:
  static bool has_vision_layout(const Tensor& tensor) {
    return tensor.stride(2) == 72 && tensor.stride(3) == 1 &&
           is_aligned_16(tensor);
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_FLASH_ATTN_WITH_KVCACHE_DISPATCH_H_
