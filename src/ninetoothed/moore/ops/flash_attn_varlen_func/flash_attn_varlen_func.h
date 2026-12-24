#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_H_

#include "moore_kernels.hpp"
#include "ninetoothed/ops/flash_attn_varlen_func/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFlashAttnVarlenFuncBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::moore::nt_moore_prefill_hd256_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::moore::nt_moore_prefill_hd256_fp16;
};

}  // namespace detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMoore, 9>
    : public triton_aot::FlashAttnVarlenFuncDispatch<
          detail::MooreFlashAttnVarlenFuncBackend> {
 public:
  using FlashAttnVarlenFuncDispatch::FlashAttnVarlenFuncDispatch;
  using FlashAttnVarlenFuncDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_H_
