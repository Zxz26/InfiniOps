#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_

#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/rotary_embedding/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreRotaryEmbeddingTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr int64_t kMaxTokens = 32;
  static constexpr bool kAllow2DPositions = false;
  static constexpr bool kAllow2DQK = false;
  static constexpr bool kCheckOffsetInverse = true;
  static constexpr bool kRequireTokenStrideDiv16 = false;
  static constexpr bool kCheckKeyAligned16 = false;
  static constexpr int64_t kMaxTotalHeads = 0;
  static constexpr bool kRequireAdjacentQK = true;
  static constexpr bool kRequireTotalHeadsStride = true;
  static constexpr bool kAllowToken1DifferentStride = true;

  static constexpr auto bf16() {
    return ::ninetoothed::moore::nt_moore_rope_neox128_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::moore::nt_moore_rope_neox128_fp16;
  }
};

}  // namespace detail

template <>
class Operator<RotaryEmbedding, Device::Type::kMoore, 9>
    : public ninetoothed::RotaryEmbeddingDispatch<
          detail::MooreRotaryEmbeddingTraits> {
 public:
  using RotaryEmbeddingDispatch::RotaryEmbeddingDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_
