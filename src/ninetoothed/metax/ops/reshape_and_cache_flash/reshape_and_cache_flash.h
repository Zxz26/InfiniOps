#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_

#include "metax_kernels.hpp"
#include "ninetoothed/ops/reshape_and_cache_flash/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxReshapeAndCacheFlashTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;

  static constexpr auto bf16() {
    return ::ninetoothed::metax::nt_metax_reshape_and_cache_flash_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::metax::nt_metax_reshape_and_cache_flash_fp16;
  }
};

}  // namespace detail

template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kMetax, 9>
    : public ninetoothed::ReshapeAndCacheFlashDispatch<
          detail::MetaxReshapeAndCacheFlashTraits> {
 public:
  using ReshapeAndCacheFlashDispatch::ReshapeAndCacheFlashDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_
