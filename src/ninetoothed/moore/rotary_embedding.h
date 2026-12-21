#pragma once

#include <optional>
#include <stdexcept>

#include "base/rotary_embedding.h"
#include "ninetoothed/moore/views.hpp"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kMoore, 9>
    : public RotaryEmbedding {
 public:
  using RotaryEmbedding::RotaryEmbedding;

  using RotaryEmbedding::operator();

  // This kernel handles NeoX RoPE (`head_size` is 128 and the token count is at
  // most 32). Other shapes fall back to the native implementation.
  static bool supports(const Tensor positions, Tensor query,
                       std::optional<Tensor> key, const Tensor cos_sin_cache,
                       const int64_t head_size, const bool is_neox,
                       const int64_t offset = 0, const bool inverse = false) {
    using namespace moore_nt;
    if (!is_neox || inverse || offset != 0 || head_size != 128 ||
        positions.ndim() != 1 || positions.dtype() != DataType::kInt64 ||
        !positions.IsContiguous() ||
        positions.device().type() != Device::Type::kMoore ||
        positions.device() != query.device()) {
      return false;
    }

    const int64_t tokens = dim(positions, 0);
    if (tokens < 1 || tokens > 32 || !is_supported_dtype(query.dtype()) ||
        cos_sin_cache.device() != query.device() ||
        cos_sin_cache.dtype() != query.dtype() || cos_sin_cache.ndim() != 2 ||
        cos_sin_cache.size(1) != 128 || !cos_sin_cache.IsContiguous() ||
        !is_aligned_16(query) || !is_aligned_16(cos_sin_cache)) {
      return false;
    }

    if (query.ndim() != 3 || dim(query, 0) != tokens || query.size(1) < 1 ||
        query.size(2) != 128 || query.stride(1) != 128 ||
        query.stride(2) != 1) {
      return false;
    }

    if (!key) {
      return tokens == 1 || query.stride(0) >= dim(query, 1) * 128;
    }

    if (key->device() != query.device() || key->dtype() != query.dtype() ||
        key->ndim() != 3 || dim(*key, 0) != tokens || key->size(1) < 1 ||
        key->size(2) != 128 || key->stride(1) != 128 || key->stride(2) != 1) {
      return false;
    }

    // Require adjacent `Q` and `K` in the packed QKV buffer so one launch
    // rotates both without overlap across tokens.
    const int64_t q_heads = dim(query, 1);
    const int64_t total_heads = q_heads + dim(*key, 1);
    const bool adjacent =
        static_cast<const char*>(key->data()) ==
        static_cast<const char*>(query.data()) + q_heads * 128 * 2;
    const bool stride_ok =
        tokens == 1 || (key->stride(0) == query.stride(0) &&
                        query.stride(0) >= total_heads * 128);
    return adjacent && stride_ok;
  }

  void operator()(const Tensor positions, Tensor query,
                  std::optional<Tensor> key, const Tensor cos_sin_cache,
                  const int64_t, const bool, const int64_t,
                  const bool) const override {
    using namespace moore_nt;
    using namespace ::ninetoothed::moore;

    const int64_t tokens = dim(query, 0);
    const int64_t q_heads = dim(query, 1);
    int64_t total_heads = q_heads;
    if (key) {
      const bool adjacent =
          static_cast<const char*>(key->data()) ==
          static_cast<const char*>(query.data()) + q_heads * 128 * 2;
      if (!adjacent || (tokens > 1 && key->stride(0) != query.stride(0))) {
        throw std::invalid_argument(
            "moore NineToothed RotaryEmbedding requires adjacent packed Q and "
            "K");
      }
      total_heads += dim(*key, 1);
    }

    const int64_t pitch = query.stride(0);
    const Arg first_half{
        query.data(), {tokens, total_heads, 64}, {pitch, 128, 1}};
    const Arg second_half{static_cast<const char*>(query.data()) + 64 * 2,
                          {tokens, total_heads, 64},
                          {pitch, 128, 1}};
    launch_by_dtype(
        nt_moore_rope_neox128_bf16, nt_moore_rope_neox128_fp16, query,
        static_cast<uint64_t>(tokens * total_heads), stream_,
        {first_half, second_half,
         Arg{cos_sin_cache.data(), {tokens, total_heads, 64}, {0, 0, 0}},
         Arg{positions.data(), {tokens, total_heads, 64}, {0, 0, 0}},
         Arg{&total_heads}, first_half, second_half});
  }
};

}  // namespace infini::ops
