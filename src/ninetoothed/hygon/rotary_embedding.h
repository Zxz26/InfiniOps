#pragma once

#include <cstdint>
#include <optional>

#include "base/rotary_embedding.h"
#include "ninetoothed/hygon/views.hpp"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kHygon, 9>
    : public RotaryEmbedding {
 public:
  using RotaryEmbedding::RotaryEmbedding;

  using RotaryEmbedding::operator();

  // This kernel handles NeoX RoPE (`head_size` is 128 and the token count is at
  // most 4). Other shapes fall back to the native implementation.
  static bool supports(const Tensor positions, Tensor query,
                       std::optional<Tensor> key, const Tensor cos_sin_cache,
                       int64_t head_size, bool is_neox,
                       int64_t rope_dim_offset = 0, bool inverse = false) {
    using namespace hygon_nt;
    if (head_size != 128 || !is_neox || rope_dim_offset != 0 || inverse ||
        query.device().type() != Device::Type::kHygon ||
        positions.device() != query.device() ||
        cos_sin_cache.device() != query.device() ||
        !is_supported_dtype(query.dtype()) ||
        cos_sin_cache.dtype() != query.dtype() ||
        positions.dtype() != DataType::kInt64 || !positions.IsContiguous() ||
        !cos_sin_cache.IsContiguous() ||
        (positions.ndim() != 1 && positions.ndim() != 2) ||
        cos_sin_cache.ndim() != 2 || dim(cos_sin_cache, 1) != 128 ||
        !is_aligned_16(query) || !is_aligned_16(cos_sin_cache)) {
      return false;
    }

    const int64_t tokens = count(positions);
    if (tokens < 1 || tokens > 4) {
      return false;
    }

    int64_t q_heads = 0;
    int64_t q_token_stride = 0;
    if (!parse_qk(positions, query, tokens, q_heads, q_token_stride)) {
      return false;
    }

    if (key) {
      if (key->device() != query.device() || key->dtype() != query.dtype() ||
          !is_aligned_16(*key)) {
        return false;
      }
      int64_t k_heads = 0;
      int64_t k_token_stride = 0;
      if (!parse_qk(positions, *key, tokens, k_heads, k_token_stride)) {
        return false;
      }
    }
    return true;
  }

  void operator()(const Tensor positions, Tensor query,
                  std::optional<Tensor> key, const Tensor cos_sin_cache,
                  int64_t head_size, bool is_neox, int64_t rope_dim_offset = 0,
                  bool inverse = false) const override {
    using namespace hygon_nt;

    const int64_t tokens = count(positions);
    int64_t q_heads = 0;
    int64_t q_token_stride = 0;
    parse_qk(positions, query, tokens, q_heads, q_token_stride);

    if (key) {
      int64_t k_heads = 0;
      int64_t k_token_stride = 0;
      parse_qk(positions, *key, tokens, k_heads, k_token_stride);

      // Fuse adjacent `Q` and `K` slices into one 3D launch without touching
      // `V`.
      const auto* q_bytes = static_cast<const uint8_t*>(query.data());
      const auto* k_bytes = static_cast<const uint8_t*>(key->data());
      const std::ptrdiff_t expected_offset =
          static_cast<std::ptrdiff_t>(q_heads * 128 * 2);
      if ((tokens == 1 || q_token_stride == k_token_stride) &&
          k_bytes == q_bytes + expected_offset) {
        launch_heads(query, positions, cos_sin_cache, tokens, q_heads + k_heads,
                     q_token_stride);
        return;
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
                       int64_t tokens, int64_t& heads, int64_t& token_stride) {
    const std::size_t pos_ndim = positions.ndim();
    if (tensor.ndim() != pos_ndim + 1 && tensor.ndim() != pos_ndim + 2) {
      return false;
    }
    if (tensor.stride(-1) != 1) {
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
      heads = static_cast<int64_t>(tensor.size(-2));
    } else {
      const int64_t hidden = static_cast<int64_t>(tensor.size(-1));
      if (hidden <= 0 || hidden % 128 != 0) {
        return false;
      }
      heads = hidden / 128;
    }

    token_stride = tensor.stride(pos_ndim - 1);
    return heads > 0 && (tokens == 1 || token_stride >= heads * 128);
  }

  void launch_heads(const Tensor& target, const Tensor& positions,
                    const Tensor& cos_sin_cache, int64_t tokens, int64_t heads,
                    int64_t token_stride) const {
    using namespace hygon_nt;
    using namespace ::ninetoothed::hygon;

    const auto* base = static_cast<const uint8_t*>(target.data());
    const void* first_ptr = base;
    const void* second_ptr = base + 64 * 2;
    const Arg first_half{
        first_ptr, {tokens, heads, 64}, {token_stride, 128, 1}};
    const Arg second_half{
        second_ptr, {tokens, heads, 64}, {token_stride, 128, 1}};
    const Arg cache_view{cos_sin_cache.data(), {tokens, heads, 64}, {0, 0, 0}};
    const Arg pos_view{positions.data(), {tokens, heads, 64}, {0, 0, 0}};

    launch_by_dtype(nt_hygon_rope_neox_128_bf16, nt_hygon_rope_neox_128_fp16,
                    target, static_cast<uint64_t>(tokens * heads), stream_,
                    {first_half, second_half, cache_view, pos_view, Arg{&heads},
                     first_half, second_half});
  }
};

}  // namespace infini::ops
