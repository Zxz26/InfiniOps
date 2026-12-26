#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/reshape_and_cache_flash/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarReshapeAndCacheFlashTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;

  static constexpr auto bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_reshape_and_cache_flash_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_reshape_and_cache_flash_fp16;
  }
};

}  // namespace detail

template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kIluvatar, 9>
    : public ninetoothed::ReshapeAndCacheFlashDispatch<
          detail::IluvatarReshapeAndCacheFlashTraits> {
 public:
  using ReshapeAndCacheFlashDispatch::ReshapeAndCacheFlashDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_
