#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_CHUNK_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_CHUNK_GATED_DELTA_RULE_H_

#include <cstddef>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/chunk_gated_delta_rule/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxChunkGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr auto kChunkMeta =
      ::ninetoothed::metax::nt_metax_gdn_chunk_meta;
  static constexpr auto kKgramBf16 =
      ::ninetoothed::metax::nt_metax_chunk_gdr_kgram_bf16;
  static constexpr auto kKgramFp16 =
      ::ninetoothed::metax::nt_metax_chunk_gdr_kgram_fp16;
  static constexpr auto kInvWuBf16 =
      ::ninetoothed::metax::nt_metax_chunk_gdr_inv_wu_bf16;
  static constexpr auto kInvWuFp16 =
      ::ninetoothed::metax::nt_metax_chunk_gdr_inv_wu_fp16;
  static constexpr auto kStateBf16 =
      ::ninetoothed::metax::nt_metax_chunk_gdr_state_bf16;
  static constexpr auto kStateFp16 =
      ::ninetoothed::metax::nt_metax_chunk_gdr_state_fp16;
  static constexpr auto kOutBf16 =
      ::ninetoothed::metax::nt_metax_chunk_gdr_out_bf16;
  static constexpr auto kOutFp16 =
      ::ninetoothed::metax::nt_metax_chunk_gdr_out_fp16;

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::metax::metax_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kMetax, 9>
    : public ninetoothed::ChunkGatedDeltaRuleDispatch<
          detail::MetaxChunkGatedDeltaRuleBackend> {
 public:
  using ChunkGatedDeltaRuleDispatch::ChunkGatedDeltaRuleDispatch;
  using ChunkGatedDeltaRuleDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_CHUNK_GATED_DELTA_RULE_H_
