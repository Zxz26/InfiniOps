#ifndef INFINI_OPS_NINETOOTHED_OPS_ROTARY_EMBEDDING_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_ROTARY_EMBEDDING_DISPATCH_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "base/rotary_embedding.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Traits>
class RotaryEmbeddingDispatch : public RotaryEmbedding {
 public:
  using RotaryEmbedding::RotaryEmbedding;

  using RotaryEmbedding::operator();

  static bool supports(const Tensor positions, Tensor query,
                       std::optional<Tensor> key, const Tensor cos_sin_cache,
                       int64_t head_size, bool is_neox,
                       int64_t rope_dim_offset = 0, bool inverse = false) {
    if (head_size != 128 || !is_neox) {
      return false;
    }
    if constexpr (Traits::kCheckOffsetInverse) {
      if (rope_dim_offset != 0 || inverse) {
        return false;
      }
    }
    if (!all_on_device(Traits::kDevice, query, positions, cos_sin_cache) ||
        !all_same_dtype(query, cos_sin_cache) ||
        positions.dtype() != DataType::kInt64 || !positions.IsContiguous() ||
        !cos_sin_cache.IsContiguous() || cos_sin_cache.ndim() != 2 ||
        dim(cos_sin_cache, 1) != 128 || !all_aligned_16(query, cos_sin_cache)) {
      return false;
    }
    if constexpr (Traits::kAllow2DPositions) {
      if (positions.ndim() != 1 && positions.ndim() != 2) {
        return false;
      }
    } else {
      if (positions.ndim() != 1) {
        return false;
      }
    }

    const int64_t tokens = count(positions);
    if (tokens < 1 || tokens > Traits::kMaxTokens) {
      return false;
    }

    int64_t q_heads = 0;
    int64_t q_token_stride = 0;
    if (!parse_qk(positions, query, tokens, &q_heads, &q_token_stride)) {
      return false;
    }
    if constexpr (Traits::kRequireTokenStrideDiv16) {
      if (q_token_stride % 16 != 0) {
        return false;
      }
    }

    if (!key) {
      if constexpr (Traits::kMaxTotalHeads > 0) {
        return q_heads >= 1 && q_heads <= Traits::kMaxTotalHeads;
      }
      return true;
    }

    if (key->device() != query.device() || key->dtype() != query.dtype()) {
      return false;
    }
    if constexpr (Traits::kCheckKeyAligned16) {
      if (!is_aligned_16(*key)) {
        return false;
      }
    }
    int64_t k_heads = 0;
    int64_t k_token_stride = 0;
    if (!parse_qk(positions, *key, tokens, &k_heads, &k_token_stride)) {
      return false;
    }

    const int64_t total_heads = q_heads + k_heads;
    if constexpr (Traits::kMaxTotalHeads > 0) {
      if (total_heads < 2 || total_heads > Traits::kMaxTotalHeads) {
        return false;
      }
    }

    if constexpr (Traits::kRequireAdjacentQK) {
      const auto* q_bytes = static_cast<const uint8_t*>(query.data());
      const auto* k_bytes = static_cast<const uint8_t*>(key->data());
      const bool adjacent =
          k_bytes == q_bytes + static_cast<std::ptrdiff_t>(q_heads * 128 * 2);
      const bool stride_match =
          Traits::kAllowToken1DifferentStride
              ? (tokens == 1 || k_token_stride == q_token_stride)
              : (k_token_stride == q_token_stride);
      if (!adjacent || !stride_match) {
        return false;
      }
      if constexpr (Traits::kRequireTotalHeadsStride) {
        if (tokens > 1 && q_token_stride < total_heads * 128) {
          return false;
        }
      }
    }
    return true;
  }

  void operator()(const Tensor positions, Tensor query,
                  std::optional<Tensor> key, const Tensor cos_sin_cache,
                  int64_t, bool, int64_t, bool) const override {
    const int64_t tokens = count(positions);
    int64_t q_heads = 0;
    int64_t q_token_stride = 0;
    parse_qk(positions, query, tokens, &q_heads, &q_token_stride);

    if (key) {
      int64_t k_heads = 0;
      int64_t k_token_stride = 0;
      parse_qk(positions, *key, tokens, &k_heads, &k_token_stride);

      const auto* q_bytes = static_cast<const uint8_t*>(query.data());
      const auto* k_bytes = static_cast<const uint8_t*>(key->data());
      const std::ptrdiff_t expected_offset =
          static_cast<std::ptrdiff_t>(q_heads * 128 * 2);
      const bool adjacent = (k_bytes == q_bytes + expected_offset);
      const bool same_stride =
          (tokens == 1 || q_token_stride == k_token_stride);

      if (adjacent && same_stride) {
        launch_heads(query, positions, cos_sin_cache, tokens, q_heads + k_heads,
                     q_token_stride);
        return;
      }
      if constexpr (Traits::kRequireAdjacentQK) {
        throw std::invalid_argument(
            "NineToothed RotaryEmbedding requires adjacent packed Q and K");
      }
      launch_heads(query, positions, cos_sin_cache, tokens, q_heads,
                   q_token_stride);
      launch_heads(*key, positions, cos_sin_cache, tokens, k_heads,
                   k_token_stride);
      return;
    }

    launch_heads(query, positions, cos_sin_cache, tokens, q_heads,
                 q_token_stride);
  }

 private:
  static bool parse_qk(const Tensor& positions, const Tensor& tensor,
                       int64_t tokens, int64_t* heads, int64_t* token_stride) {
    const std::size_t pos_ndim = positions.ndim();
    const bool valid_ndim =
        tensor.ndim() == pos_ndim + 2 ||
        (Traits::kAllow2DQK && tensor.ndim() == pos_ndim + 1);
    if (!valid_ndim || tensor.stride(-1) != 1) {
      return false;
    }

    if (pos_ndim == 1) {
      if (tensor.size(0) != positions.size(0)) {
        return false;
      }
    } else {
      if (tensor.size(0) != positions.size(0) ||
          tensor.size(1) != positions.size(1)) {
        return false;
      }
      if (tensor.size(0) > 1 &&
          tensor.stride(0) !=
              static_cast<int64_t>(tensor.size(1)) * tensor.stride(1)) {
        return false;
      }
    }

    if (tensor.ndim() == pos_ndim + 2) {
      if (tensor.size(-1) != 128 || tensor.stride(-2) != 128) {
        return false;
      }
      *heads = static_cast<int64_t>(tensor.size(-2));
    } else {
      const int64_t hidden = static_cast<int64_t>(tensor.size(-1));
      if (hidden <= 0 || hidden % 128 != 0) {
        return false;
      }
      *heads = hidden / 128;
    }

    *token_stride = tensor.stride(pos_ndim - 1);
    return *heads > 0 && (tokens == 1 || *token_stride >= *heads * 128);
  }

  void launch_heads(const Tensor& target, const Tensor& positions,
                    const Tensor& cos_sin_cache, int64_t tokens, int64_t heads,
                    int64_t token_stride) const {
    using Arg = TritonArg<typename Traits::View>;

    const auto* base = static_cast<const uint8_t*>(target.data());
    const Arg first_half{base, {tokens, heads, 64}, {token_stride, 128, 1}};
    const Arg second_half{
        base + 64 * 2, {tokens, heads, 64}, {token_stride, 128, 1}};
    const Arg cache_view{cos_sin_cache.data(), {tokens, heads, 64}, {0, 0, 0}};
    const Arg pos_view{positions.data(), {tokens, heads, 64}, {0, 0, 0}};

    launch_by_dtype<typename Traits::View>(
        Traits::bf16(), Traits::fp16(), target,
        static_cast<uint64_t>(tokens * heads), stream_,
        {first_half, second_half, cache_view, pos_view, Arg{&heads}, first_half,
         second_half});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_ROTARY_EMBEDDING_DISPATCH_H_
