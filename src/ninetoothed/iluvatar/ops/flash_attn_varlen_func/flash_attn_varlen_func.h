#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_

#include <cstdint>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/flash_attn_varlen_func/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFlashAttnVarlenFuncTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr bool kAllowKv2 = true;
  static constexpr int64_t kQTile = 64;
  static constexpr int64_t kTilesPerPage = 4;
  static constexpr int64_t kMinTokens = 16;
  static constexpr int64_t kMinMaxSeqlenQ = 64;
  static constexpr bool kStrictQStride = true;
  static constexpr bool kStrictChecks = false;

  static ninetoothed::TritonKernelFn<View> bf16(int64_t kv_heads) {
    return (kv_heads == 2)
               ? ::ninetoothed::iluvatar::nt_iluvatar_prefill_kv2_bf16
               : ::ninetoothed::iluvatar::nt_iluvatar_prefill_kv4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> fp16(int64_t kv_heads) {
    return (kv_heads == 2)
               ? ::ninetoothed::iluvatar::nt_iluvatar_prefill_kv2_fp16
               : ::ninetoothed::iluvatar::nt_iluvatar_prefill_kv4_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kIluvatar, 9>
    : public ninetoothed::FlashAttnVarlenFuncDispatch<
          detail::IluvatarFlashAttnVarlenFuncTraits> {
 public:
  using FlashAttnVarlenFuncDispatch::FlashAttnVarlenFuncDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_
