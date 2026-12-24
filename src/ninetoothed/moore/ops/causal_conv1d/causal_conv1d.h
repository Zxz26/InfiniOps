#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_CAUSAL_CONV1D_CAUSAL_CONV1D_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_CAUSAL_CONV1D_CAUSAL_CONV1D_H_

#include <cstddef>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/causal_conv1d/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreCausalConv1dBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kChunkMeta =
      ::ninetoothed::moore::nt_moore_gdn_chunk_meta;
  static constexpr auto kDecodeBf16 =
      ::ninetoothed::moore::nt_moore_conv1d_decode_bf16;
  static constexpr auto kDecodeFp16 =
      ::ninetoothed::moore::nt_moore_conv1d_decode_fp16;
  static constexpr auto kPrefillBf16 =
      ::ninetoothed::moore::nt_moore_conv1d_prefill_bf16;
  static constexpr auto kPrefillFp16 =
      ::ninetoothed::moore::nt_moore_conv1d_prefill_fp16;
  static constexpr auto kStateUpdateBf16 =
      ::ninetoothed::moore::nt_moore_conv1d_state_update_bf16;
  static constexpr auto kStateUpdateFp16 =
      ::ninetoothed::moore::nt_moore_conv1d_state_update_fp16;

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::moore::moore_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<CausalConv1d, Device::Type::kMoore, 9>
    : public triton_aot::CausalConv1dDispatch<
          detail::MooreCausalConv1dBackend> {
 public:
  using CausalConv1dDispatch::CausalConv1dDispatch;
  using CausalConv1dDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_CAUSAL_CONV1D_CAUSAL_CONV1D_H_
