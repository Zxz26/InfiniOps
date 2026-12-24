#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/flash_attn_varlen_func/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFlashAttnVarlenFuncBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_prefill_hd256_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_prefill_hd256_fp16;
};

}  // namespace detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kIluvatar, 9>
    : public triton_aot::FlashAttnVarlenFuncDispatch<
          detail::IluvatarFlashAttnVarlenFuncBackend> {
 public:
  using FlashAttnVarlenFuncDispatch::FlashAttnVarlenFuncDispatch;
  using FlashAttnVarlenFuncDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_
