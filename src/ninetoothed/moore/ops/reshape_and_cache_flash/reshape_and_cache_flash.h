#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_

#include <string>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/reshape_and_cache_flash/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreReshapeAndCacheFlashTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;

  static constexpr auto bf16() {
    return ::ninetoothed::moore::nt_moore_reshape_and_cache_flash_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::moore::nt_moore_reshape_and_cache_flash_fp16;
  }
};

}  // namespace detail

template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kMoore, 9>
    : public ninetoothed::ReshapeAndCacheFlashDispatch<
          detail::MooreReshapeAndCacheFlashTraits> {
 public:
  using ReshapeAndCacheFlashDispatch::ReshapeAndCacheFlashDispatch;

  static bool supports(const Tensor key, const Tensor value,
                       const Tensor slot_mapping, const Tensor k_scale,
                       const Tensor v_scale, const std::string kv_cache_dtype,
                       const Tensor key_cache, const Tensor value_cache) {
    if (ninetoothed::dim(slot_mapping, 0) < 64) {
      return false;
    }
    return ReshapeAndCacheFlashDispatch::supports(
        key, value, slot_mapping, k_scale, v_scale, kv_cache_dtype, key_cache,
        value_cache);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_RESHAPE_AND_CACHE_FLASH_RESHAPE_AND_CACHE_FLASH_H_
