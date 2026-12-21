#pragma once

#include <cstdint>
#include <optional>

#include "base/rotary_embedding.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kMetax, 9>
    : public RotaryEmbedding {
 public:
  using RotaryEmbedding::RotaryEmbedding;

  using RotaryEmbedding::operator();

  // This kernel handles NeoX RoPE (`head_size` is 128 and the token count is at
  // most 32). Other shapes fall back to the native implementation.
  static bool supports(const Tensor positions, Tensor query,
                       std::optional<Tensor> key, const Tensor cos_sin_cache,
                       const int64_t head_size, const bool is_neox,
                       const int64_t, const bool) {
    using namespace metax_nt;
    if (!is_neox || head_size != 128 || positions.ndim() != 1 ||
        positions.dtype() != DataType::kInt64 || !positions.IsContiguous() ||
        positions.device().type() != Device::Type::kMetax ||
        cos_sin_cache.ndim() != 2 || dim(cos_sin_cache, 1) != 128 ||
        !cos_sin_cache.IsContiguous() || !is_supported_dtype(query.dtype()) ||
        query.dtype() != cos_sin_cache.dtype() ||
        query.device() != positions.device() ||
        cos_sin_cache.device() != positions.device() || !is_aligned_16(query) ||
        !is_aligned_16(cos_sin_cache)) {
      return false;
    }

    int64_t tokens = 0;
    int64_t q_heads = 0;
    int64_t q_token_stride = 0;
    if (!parse_view(query, &tokens, &q_heads, &q_token_stride)) {
      return false;
    }
    // Using one warp per head outperforms the native path for up to 32 tokens,
    // including decode at `B=1..16` and `I=32`.
    if (tokens < 1 || tokens > 32 || tokens != dim(positions, 0) ||
        q_token_stride % 16 != 0) {
      return false;
    }

    if (key.has_value()) {
      int64_t k_tokens = 0;
      int64_t k_heads = 0;
      int64_t k_token_stride = 0;
      if (key->dtype() != query.dtype() || key->device() != query.device() ||
          !is_aligned_16(*key) ||
          !parse_view(*key, &k_tokens, &k_heads, &k_token_stride) ||
          k_tokens != tokens || k_token_stride != q_token_stride) {
        return false;
      }
      // Require `K` immediately after `Q` in the packed token row so one kernel
      // can rotate both.
      const auto* q_ptr = static_cast<const uint8_t*>(query.data());
      const auto* k_ptr = static_cast<const uint8_t*>(key->data());
      if (k_ptr != q_ptr + static_cast<std::ptrdiff_t>(q_heads * 128 * 2)) {
        return false;
      }
    }
    return true;
  }

  void operator()(const Tensor positions, Tensor query,
                  std::optional<Tensor> key, const Tensor cos_sin_cache,
                  const int64_t, const bool, const int64_t,
                  const bool) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    int64_t tokens = 0;
    int64_t heads = 0;
    int64_t token_stride = 0;
    parse_view(query, &tokens, &heads, &token_stride);
    if (key.has_value()) {
      int64_t k_tokens = 0;
      int64_t k_heads = 0;
      int64_t k_stride = 0;
      parse_view(*key, &k_tokens, &k_heads, &k_stride);
      heads += k_heads;
    }

    const auto* base = static_cast<const uint8_t*>(query.data());
    const Arg first_half{base, {tokens, heads, 64}, {token_stride, 128, 1}};
    const Arg second_half{
        base + 64 * 2, {tokens, heads, 64}, {token_stride, 128, 1}};
    const Arg cache_view{cos_sin_cache.data(), {tokens, heads, 64}, {0, 0, 0}};
    const Arg pos_view{positions.data(), {tokens, heads, 64}, {0, 0, 0}};

    launch_by_dtype(nt_metax_rope_neox_128_bf16, nt_metax_rope_neox_128_fp16,
                    query, static_cast<uint64_t>(tokens * heads), stream_,
                    {first_half, second_half, cache_view, pos_view, Arg{&heads},
                     first_half, second_half});
  }

 private:
  static bool parse_view(const Tensor& t, int64_t* tokens, int64_t* heads,
                         int64_t* token_stride) {
    if (t.ndim() == 3) {
      if (t.size(2) != 128 || t.stride(2) != 1 || t.stride(1) != 128) {
        return false;
      }
      *tokens = static_cast<int64_t>(t.size(0));
      *heads = static_cast<int64_t>(t.size(1));
      *token_stride = t.stride(0);
      return *heads >= 1 && (*tokens == 1 || *token_stride >= *heads * 128);
    }
    if (t.ndim() == 2) {
      if (t.size(1) % 128 != 0 || t.stride(1) != 1) {
        return false;
      }
      *tokens = static_cast<int64_t>(t.size(0));
      *heads = static_cast<int64_t>(t.size(1)) / 128;
      *token_stride = t.stride(0);
      return *heads >= 1 && (*tokens == 1 || *token_stride >= *heads * 128);
    }
    return false;
  }
};

}  // namespace infini::ops
