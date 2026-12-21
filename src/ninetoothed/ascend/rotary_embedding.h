#ifndef INFINI_OPS_NINETOOTHED_ASCEND_ROTARY_EMBEDDING_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_ROTARY_EMBEDDING_H_

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "acl/acl.h"
#include "base/rotary_embedding.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

inline constexpr std::uintptr_t kAscendRotaryCacheAlignment = 32;

template <>
struct CacheKeyBuilder<RotaryEmbedding> {
  template <typename... Args>
  detail::CacheKey operator()(const Config& config, const Tensor& positions,
                              const Tensor& query,
                              const std::optional<Tensor>& key,
                              const Tensor& cos_sin_cache,
                              const Args&... tail) const {
    auto result =
        detail::CacheKey::Build(config.implementation_index(), positions, query,
                                key, cos_sin_cache, tail...);
    if (query.device().type() == Device::Type::kAscend) {
      result.AbsorbAlignment(cos_sin_cache, kAscendRotaryCacheAlignment);
    }
    return result;
  }
};

template <>
class Operator<RotaryEmbedding, Device::Type::kAscend, 9>
    : public RotaryEmbedding {
 public:
  using RotaryEmbedding::RotaryEmbedding;

  using RotaryEmbedding::operator();

  // This kernel handles NeoX RoPE (`head_size` is 128 and the token count is at
  // most 512). Other shapes fall back to the native implementation.
  static bool supports(const Tensor positions, const Tensor query,
                       const std::optional<Tensor> key,
                       const Tensor cos_sin_cache, const int64_t head_size,
                       const bool is_neox, const int64_t rope_dim_offset = 0,
                       const bool /*inverse*/ = false) {
    if (!is_neox) return false;
    if (positions.dtype() != DataType::kInt64 || !positions.IsContiguous()) {
      return false;
    }
    const auto dt = query.dtype();
    if ((dt != DataType::kBFloat16 && dt != DataType::kFloat16) ||
        cos_sin_cache.dtype() != dt) {
      return false;
    }
    if (cos_sin_cache.ndim() != 2 || !cos_sin_cache.IsContiguous() ||
        reinterpret_cast<std::uintptr_t>(cos_sin_cache.data()) %
                kAscendRotaryCacheAlignment !=
            0) {
      return false;
    }
    const int64_t rot_dim = static_cast<int64_t>(cos_sin_cache.size(1));
    if (rot_dim <= 0 || (rot_dim % 32) != 0 || rot_dim > 256) return false;
    if (rope_dim_offset < 0 || rope_dim_offset + rot_dim > head_size) {
      return false;
    }
    if (positions.ndim() != 1 || query.ndim() < 2 || query.stride(-1) != 1 ||
        query.size(0) != positions.size(0)) {
      return false;
    }
    // Native ACLNN overtakes the AscendC kernel above 512 tokens on 910B2.
    if (query.size(0) > 512) return false;
    if (key.has_value()) {
      if (key->dtype() != dt || key->stride(-1) != 1) {
        return false;
      }
    }
    return true;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor positions, Tensor query,
                  std::optional<Tensor> key, const Tensor cos_sin_cache,
                  int64_t /*head_size*/, bool /*is_neox*/,
                  int64_t rope_dim_offset = 0,
                  bool inverse = false) const override {
    if (num_tokens_ == 0) return;
    const auto launch = query.dtype() == DataType::kFloat16
                            ? launch_nt_ascend_rope_neox_fp16
                            : launch_nt_ascend_rope_neox_bf16;
    const auto rotate = [&](const Tensor& tensor, int64_t heads,
                            int64_t token_stride, int64_t head_stride) {
      const int status =
          launch(reinterpret_cast<int64_t>(positions.data()),
                 reinterpret_cast<int64_t>(tensor.data()),
                 reinterpret_cast<int64_t>(cos_sin_cache.data()), num_tokens_,
                 heads, rot_dim_, token_stride, head_stride, rope_dim_offset,
                 inverse, static_cast<aclrtStream>(stream_));
      if (status != 0) {
        throw std::runtime_error(
            "NineToothed Ascend RotaryEmbedding launch failed");
      }
    };
    rotate(query, num_heads_, query_token_stride_, query_head_stride_);
    if (key && num_kv_heads_ > 0) {
      rotate(*key, num_kv_heads_, key_token_stride_, key_head_stride_);
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_ROTARY_EMBEDDING_H_
