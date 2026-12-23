#ifndef INFINI_OPS_NINETOOTHED_ASCEND_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_FLASH_ATTN_WITH_KVCACHE_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "base/flash_attn_with_kvcache.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kAscend, 9>
    : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;
  using FlashAttnWithKvcache::operator();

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
        "Ascend NineToothed FlashAttnWithKvcache does not support scalar "
        "cache_seqlens");
  }

  // Zero-sync Split-KV paged causal decode; non-causal dense vision attention
  // falls through to slot 0 (`aclnnPromptFlashAttentionV3`).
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
    if (!block_table || !cache_seqlens || !causal || k || v || rotary_cos ||
        rotary_sin || cache_batch_idx || cache_leftpad || alibi_slopes ||
        softcap != 0.0 || num_splits != 0 || return_softmax_lse ||
        softmax_lse || window_size != std::vector<int64_t>{-1, -1}) {
      return false;
    }
    const auto dt = q.dtype();
    if (dt != DataType::kBFloat16 && dt != DataType::kFloat16) {
      return false;
    }
    const int64_t head_dim = static_cast<int64_t>(q.size(3));
    if (q.size(1) != 1 || head_dim <= 0 || head_dim > 128 ||
        (head_dim % 16) != 0 || k_cache.shape() != v_cache.shape()) {
      return false;
    }
    if (!k_cache.IsContiguous() || !v_cache.IsContiguous() ||
        !block_table->IsContiguous() || !cache_seqlens->IsContiguous()) {
      return false;
    }
    if (block_table->dtype() != DataType::kInt32 ||
        cache_seqlens->dtype() != DataType::kInt32) {
      return false;
    }
    const int64_t bound = FlashAttnWithKvcacheConfig::BoundFrom(config);
    const int64_t max_cap =
        static_cast<int64_t>(block_table->size(1)) *
        static_cast<int64_t>(k_cache.size(1));
    if (bound > 0 && max_cap < bound) {
      return false;
    }
    // For large batches (B >= 8) at long contexts (> 768), native Cube
    // `aclnnIncreFlashAttentionV4` (313 TFLOPS AIC) overtakes pure AIV vector.
    if (q.size(0) >= 8 && (bound == 0 || bound > 768)) {
      return false;
    }
    return true;
  }

  bool capture_safe() const override { return true; }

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
                  const std::optional<double> softmax_scale,
                  const bool /*causal*/,
                  const std::vector<int64_t> /*window_size*/,
                  const double /*softcap*/, const bool /*rotary_interleaved*/,
                  const int64_t /*num_splits*/,
                  const bool /*return_softmax_lse*/, Tensor out,
                  std::optional<Tensor> /*softmax_lse*/) const override {
    const int64_t batch_size = static_cast<int64_t>(q.size(0));
    const int64_t num_heads = static_cast<int64_t>(q.size(2));
    const int64_t num_kv_heads = static_cast<int64_t>(k_cache.size(2));
    const int64_t head_dim = static_cast<int64_t>(q.size(3));
    const int64_t page_size = static_cast<int64_t>(k_cache.size(1));
    const int64_t max_blocks = static_cast<int64_t>(block_table->size(1));
    const int64_t bound =
        config_ptr_ ? FlashAttnWithKvcacheConfig::BoundFrom(*config_ptr_) : 0;
    const int64_t max_cap =
        (bound > 0) ? bound : (max_blocks * page_size);

    const int64_t groups = batch_size * num_kv_heads;
    int64_t splits = 1;
    if (groups < 48 && max_cap > 64) {
      const int64_t by_cores = (48 + groups - 1) / groups;
      const int64_t by_len = std::max<int64_t>(1, max_cap / 64);
      splits = std::min<int64_t>(16, std::min(by_cores, by_len));
    } else if (groups > 48 && (groups % 48) != 0 && max_cap >= 512) {
      // Balance partial waves across 48 AIV cores (e.g. 64*3 = 192 = 4*48).
      int64_t best_s = 1;
      int64_t best_num = (groups + 47) / 48;
      int64_t best_den = 1;
      for (int64_t s : {2, 3}) {
        const int64_t waves = (groups * s + 47) / 48;
        if (waves * best_den < best_num * s) {
          best_s = s;
          best_num = waves;
          best_den = s;
        }
      }
      splits = best_s;
    }

    auto stream = static_cast<aclrtStream>(stream_);
    int64_t partial_out_ptr = 0;
    int64_t partial_ml_ptr = 0;
    if (splits > 1) {
      const std::size_t out_bytes =
          static_cast<std::size_t>(batch_size * num_heads * splits * head_dim) *
          sizeof(float);
      const std::size_t aligned_out = (out_bytes + 31) / 32 * 32;
      const std::size_t ml_bytes =
          static_cast<std::size_t>(batch_size * num_heads * splits * 2) *
          sizeof(float);
      auto& arena = ascend::GetWorkspacePool().Ensure(
          stream, aligned_out + ml_bytes, "nt_ascend_paged_decode_scratch");
      auto* base = static_cast<std::uint8_t*>(arena.buf);
      partial_out_ptr = reinterpret_cast<int64_t>(base);
      partial_ml_ptr = reinterpret_cast<int64_t>(base + aligned_out);
    }

    const float scale = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));
    const auto launch = q.dtype() == DataType::kFloat16
                            ? launch_nt_ascend_paged_decode_fp16
                            : launch_nt_ascend_paged_decode_bf16;
    const int status = launch(
        reinterpret_cast<int64_t>(q.data()),
        reinterpret_cast<int64_t>(k_cache.data()),
        reinterpret_cast<int64_t>(v_cache.data()),
        reinterpret_cast<int64_t>(block_table->data()),
        reinterpret_cast<int64_t>(cache_seqlens->data()), partial_out_ptr,
        partial_ml_ptr, reinterpret_cast<int64_t>(out.data()), batch_size,
        num_heads, num_kv_heads, head_dim, page_size, max_blocks, splits,
        static_cast<int64_t>(q.stride(0)), static_cast<int64_t>(q.stride(2)),
        static_cast<int64_t>(out.stride(0)),
        static_cast<int64_t>(out.stride(2)), scale, stream);
    if (status != 0) {
      throw std::runtime_error(
          "NineToothed Ascend FlashAttnWithKvcache launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_FLASH_ATTN_WITH_KVCACHE_H_
