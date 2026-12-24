#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_CHUNK_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_CHUNK_GATED_DELTA_RULE_H_

#include <cstddef>

#include "ninetoothed/ops/chunk_gated_delta_rule/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaChunkGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr auto kChunkMeta =
      ::ninetoothed::nvidia::nt_nvidia_gdn_chunk_meta;
  static constexpr auto kKgramBf16 =
      ::ninetoothed::nvidia::nt_nvidia_chunk_gdr_kgram_bf16;
  static constexpr auto kKgramFp16 =
      ::ninetoothed::nvidia::nt_nvidia_chunk_gdr_kgram_fp16;
  static constexpr auto kInvWuBf16 =
      ::ninetoothed::nvidia::nt_nvidia_chunk_gdr_inv_wu_bf16;
  static constexpr auto kInvWuFp16 =
      ::ninetoothed::nvidia::nt_nvidia_chunk_gdr_inv_wu_fp16;
  static constexpr auto kStateBf16 =
      ::ninetoothed::nvidia::nt_nvidia_chunk_gdr_state_bf16;
  static constexpr auto kStateFp16 =
      ::ninetoothed::nvidia::nt_nvidia_chunk_gdr_state_fp16;
  static constexpr auto kOutBf16 =
      ::ninetoothed::nvidia::nt_nvidia_chunk_gdr_out_bf16;
  static constexpr auto kOutFp16 =
      ::ninetoothed::nvidia::nt_nvidia_chunk_gdr_out_fp16;

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::nvidia::nvidia_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kNvidia, 9>
    : public triton_aot::ChunkGatedDeltaRuleDispatch<
          detail::NvidiaChunkGatedDeltaRuleBackend> {
 public:
  using ChunkGatedDeltaRuleDispatch::ChunkGatedDeltaRuleDispatch;
  using ChunkGatedDeltaRuleDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_CHUNK_GATED_DELTA_RULE_H_
