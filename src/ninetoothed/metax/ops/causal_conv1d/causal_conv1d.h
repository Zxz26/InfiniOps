#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_CAUSAL_CONV1D_CAUSAL_CONV1D_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_CAUSAL_CONV1D_CAUSAL_CONV1D_H_

#include <cstddef>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/causal_conv1d/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxCausalConv1dBackend {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr auto kChunkMeta =
      ::ninetoothed::metax::nt_metax_gdn_chunk_meta;
  static constexpr auto kDecodeBf16 =
      ::ninetoothed::metax::nt_metax_conv1d_decode_bf16;
  static constexpr auto kDecodeFp16 =
      ::ninetoothed::metax::nt_metax_conv1d_decode_fp16;
  static constexpr auto kPrefillBf16 =
      ::ninetoothed::metax::nt_metax_conv1d_prefill_bf16;
  static constexpr auto kPrefillFp16 =
      ::ninetoothed::metax::nt_metax_conv1d_prefill_fp16;
  static constexpr auto kStateUpdateBf16 =
      ::ninetoothed::metax::nt_metax_conv1d_state_update_bf16;
  static constexpr auto kStateUpdateFp16 =
      ::ninetoothed::metax::nt_metax_conv1d_state_update_fp16;

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::metax::metax_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<CausalConv1d, Device::Type::kMetax, 9>
    : public ninetoothed::CausalConv1dDispatch<
          detail::MetaxCausalConv1dBackend> {
 public:
  using CausalConv1dDispatch::CausalConv1dDispatch;
  using CausalConv1dDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_CAUSAL_CONV1D_CAUSAL_CONV1D_H_
