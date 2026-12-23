#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_

#include <cstdint>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/rotary_embedding/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarRotaryEmbeddingTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr int64_t kMaxTokens = 32;
  static constexpr bool kAllow2DPositions = false;
  static constexpr bool kAllow2DQK = false;
  static constexpr bool kCheckOffsetInverse = true;
  static constexpr bool kRequireTokenStrideDiv16 = false;
  static constexpr bool kCheckKeyAligned16 = true;
  static constexpr int64_t kMaxTotalHeads = 32;
  static constexpr bool kRequireAdjacentQK = true;
  static constexpr bool kRequireTotalHeadsStride = false;
  static constexpr bool kAllowToken1DifferentStride = true;

  static constexpr auto bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_rope_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_rope_fp16;
  }
};

}  // namespace detail

template <>
class Operator<RotaryEmbedding, Device::Type::kIluvatar, 9>
    : public ninetoothed::RotaryEmbeddingDispatch<
          detail::IluvatarRotaryEmbeddingTraits> {
 public:
  using RotaryEmbeddingDispatch::RotaryEmbeddingDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_
