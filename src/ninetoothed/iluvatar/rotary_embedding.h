#pragma once

#include <cstdint>
#include <optional>

#include "base/rotary_embedding.h"
#include "ninetoothed/iluvatar/views.hpp"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kIluvatar, 9>
    : public RotaryEmbedding {
 public:
  using RotaryEmbedding::RotaryEmbedding;

  using RotaryEmbedding::operator();

  // This kernel handles NeoX RoPE (`head_size` is 128 and the token count is at
  // most 32). Other shapes fall back to the native implementation.
  static bool supports(Tensor positions, Tensor query,
                       std::optional<Tensor> key, Tensor cache,
                       int64_t head_size, bool neox, int64_t offset = 0,
                       bool inverse = false) {
    using namespace iluvatar_nt;
    const int64_t tokens = count(positions);
    // A single Wave64 warp fuses `Q` and `K` and outperforms the native path
    // for decode and short prefill of up to 32 tokens.
    if (!neox || inverse || offset != 0 || head_size != 128 ||
        positions.ndim() != 1 || tokens < 1 || tokens > 32 ||
        positions.dtype() != DataType::kInt64 ||
        positions.device() != query.device() || !positions.IsContiguous() ||
        cache.ndim() != 2 || cache.size(1) != 128 ||
        (query.dtype() != DataType::kBFloat16 &&
         query.dtype() != DataType::kFloat16) ||
        cache.dtype() != query.dtype() || query.device() != cache.device() ||
        !cache.IsContiguous() || !is_aligned_16(query) ||
        !is_aligned_16(cache) || query.ndim() != 3 || dim(query, 0) != tokens ||
        query.size(2) != 128 || query.stride(1) != 128 ||
        query.stride(2) != 1 ||
        (tokens > 1 && query.stride(0) < dim(query, 1) * 128)) {
      return false;
    }

    if (!key) {
      return dim(query, 1) >= 1 && dim(query, 1) <= 32;
    }
    const int64_t total_heads = dim(query, 1) + dim(*key, 1);
    if (total_heads < 2 || total_heads > 32 || key->dtype() != query.dtype() ||
        key->device() != query.device() || !is_aligned_16(*key) ||
        key->ndim() != 3 || dim(*key, 0) != tokens || key->size(2) != 128 ||
        key->stride(1) != 128 || key->stride(2) != 1 ||
        (tokens > 1 && key->stride(0) < dim(*key, 1) * 128)) {
      return false;
    }

    // Require adjacent `Q` and `K` in packed QKV so both rotate in one launch.
    const bool adjacent =
        static_cast<const char*>(key->data()) ==
            static_cast<const char*>(query.data()) + dim(query, 1) * 128 * 2 &&
        (tokens == 1 || key->stride(0) == query.stride(0));
    return adjacent;
  }

  void operator()(Tensor positions, Tensor query, std::optional<Tensor> key,
                  Tensor cache, int64_t /*head_size*/, bool /*neox*/,
                  int64_t /*offset*/, bool /*inverse*/) const override {
    using namespace iluvatar_nt;
    const int64_t tokens = dim(query, 0);
    const int64_t heads = key ? dim(query, 1) + dim(*key, 1) : dim(query, 1);
    const int64_t pitch = query.stride(0);
    const auto* base = static_cast<const char*>(query.data());
    const Arg first_half{base, {tokens, heads, 64}, {pitch, 128, 1}};
    const Arg second_half{base + 64 * 2, {tokens, heads, 64}, {pitch, 128, 1}};
    run(nt_iluvatar_rope_bf16, nt_iluvatar_rope_fp16, query,
        static_cast<uint64_t>(tokens * heads), stream_,
        {first_half, second_half,
         Arg{cache.data(), {tokens, heads, 64}, {0, 0, 0}},
         Arg{positions.data(), {tokens, heads, 64}, {0, 0, 0}}, Arg{&heads},
         first_half, second_half});
  }
};

}  // namespace infini::ops
