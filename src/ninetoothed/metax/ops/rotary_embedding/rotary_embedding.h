#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_

#include <cstdint>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/rotary_embedding/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxRotaryEmbeddingTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr int64_t kMaxTokens = 32;
  static constexpr bool kAllow2DPositions = false;
  static constexpr bool kAllow2DQK = true;
  static constexpr bool kCheckOffsetInverse = false;
  static constexpr bool kRequireTokenStrideDiv16 = true;
  static constexpr bool kCheckKeyAligned16 = true;
  static constexpr int64_t kMaxTotalHeads = 0;
  static constexpr bool kRequireAdjacentQK = true;
  static constexpr bool kRequireTotalHeadsStride = false;
  static constexpr bool kAllowToken1DifferentStride = false;

  static constexpr auto bf16() {
    return ::ninetoothed::metax::nt_metax_rope_neox_128_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::metax::nt_metax_rope_neox_128_fp16;
  }
};

}  // namespace detail

template <>
class Operator<RotaryEmbedding, Device::Type::kMetax, 9>
    : public ninetoothed::RotaryEmbeddingDispatch<
          detail::MetaxRotaryEmbeddingTraits> {
 public:
  using RotaryEmbeddingDispatch::RotaryEmbeddingDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_ROTARY_EMBEDDING_ROTARY_EMBEDDING_H_
