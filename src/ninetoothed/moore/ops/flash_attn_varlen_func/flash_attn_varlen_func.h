#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_

#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/flash_attn_varlen_func/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFlashAttnVarlenFuncTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr bool kAllowKv2 = false;
  static constexpr int64_t kQTile = 128;
  static constexpr int64_t kTilesPerPage = 8;
  static constexpr int64_t kMinTokens = 128;
  static constexpr int64_t kMinMaxSeqlenQ = 128;
  static constexpr bool kStrictQStride = false;
  static constexpr bool kStrictChecks = true;

  static ninetoothed::TritonKernelFn<View> bf16(int64_t) {
    return ::ninetoothed::moore::nt_moore_paged_prefill_bf16;
  }
  static ninetoothed::TritonKernelFn<View> fp16(int64_t) {
    return ::ninetoothed::moore::nt_moore_paged_prefill_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMoore, 9>
    : public ninetoothed::FlashAttnVarlenFuncDispatch<
          detail::MooreFlashAttnVarlenFuncTraits> {
 public:
  using FlashAttnVarlenFuncDispatch::FlashAttnVarlenFuncDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_
