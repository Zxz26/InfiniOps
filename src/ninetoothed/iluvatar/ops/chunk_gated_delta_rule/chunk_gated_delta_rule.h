#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_CHUNK_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_CHUNK_GATED_DELTA_RULE_H_

#include <cstddef>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/chunk_gated_delta_rule/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarChunkGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kChunkMeta =
      ::ninetoothed::iluvatar::nt_iluvatar_gdn_chunk_meta;
  static constexpr auto kKgramBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_chunk_gdr_kgram_bf16;
  static constexpr auto kKgramFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_chunk_gdr_kgram_fp16;
  static constexpr auto kInvWuBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_chunk_gdr_inv_wu_bf16;
  static constexpr auto kInvWuFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_chunk_gdr_inv_wu_fp16;
  static constexpr auto kStateBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_chunk_gdr_state_bf16;
  static constexpr auto kStateFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_chunk_gdr_state_fp16;
  static constexpr auto kOutBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_chunk_gdr_out_bf16;
  static constexpr auto kOutFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_chunk_gdr_out_fp16;

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::iluvatar::iluvatar_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kIluvatar, 9>
    : public triton_aot::ChunkGatedDeltaRuleDispatch<
          detail::IluvatarChunkGatedDeltaRuleBackend> {
 public:
  using ChunkGatedDeltaRuleDispatch::ChunkGatedDeltaRuleDispatch;
  using ChunkGatedDeltaRuleDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_CHUNK_GATED_DELTA_RULE_H_
