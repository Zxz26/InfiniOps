#ifndef INFINI_OPS_NINETOOTHED_ASCEND_RESHAPE_AND_CACHE_FLASH_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_RESHAPE_AND_CACHE_FLASH_H_

#include <cstdint>
#include <stdexcept>
#include <string>

#include "acl/acl.h"
#include "base/reshape_and_cache_flash.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kAscend, 9>
    : public ReshapeAndCacheFlash {
 public:
  using ReshapeAndCacheFlash::ReshapeAndCacheFlash;

  static bool supports(const Tensor key, const Tensor value,
                       const Tensor slot_mapping, const Tensor k_scale,
                       const Tensor v_scale, const std::string kv_cache_dtype,
                       const Tensor key_cache, const Tensor value_cache) {
    if (!ReshapeAndCacheFlash::SupportsCommon(key, value, slot_mapping, k_scale,
                                              v_scale, kv_cache_dtype,
                                              key_cache, value_cache)) {
      return false;
    }
    const auto dt = key.dtype();
    if (dt != DataType::kBFloat16 && dt != DataType::kFloat16) {
      return false;
    }
    if (key.size(2) != value.size(2) || key.size(2) > 256) {
      return false;
    }
    const auto slot_dt = slot_mapping.dtype();
    if (slot_dt != DataType::kInt32 && slot_dt != DataType::kInt64) {
      return false;
    }
    return slot_mapping.IsContiguous();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor key, const Tensor value,
                  const Tensor slot_mapping, const Tensor /*k_scale*/,
                  const Tensor /*v_scale*/,
                  const std::string /*kv_cache_dtype*/, Tensor key_cache,
                  Tensor value_cache) const override {
    if (num_tokens_ == 0) return;

    const auto launch = dtype_ == DataType::kFloat16
                            ? launch_nt_ascend_reshape_and_cache_flash_fp16
                            : launch_nt_ascend_reshape_and_cache_flash_bf16;
    const int32_t slot_is_i32 =
        slot_mapping.dtype() == DataType::kInt32 ? 1 : 0;
    const int status = launch(
        reinterpret_cast<int64_t>(key.data()),
        reinterpret_cast<int64_t>(value.data()),
        reinterpret_cast<int64_t>(slot_mapping.data()),
        reinterpret_cast<int64_t>(key_cache.data()),
        reinterpret_cast<int64_t>(value_cache.data()),
        static_cast<int64_t>(num_tokens_), static_cast<int64_t>(num_heads_),
        static_cast<int64_t>(head_size_), static_cast<int64_t>(block_size_),
        static_cast<int64_t>(key_cache.size(0)),
        static_cast<int64_t>(key_token_stride_),
        static_cast<int64_t>(key_head_stride_),
        static_cast<int64_t>(value_token_stride_),
        static_cast<int64_t>(value_head_stride_),
        static_cast<int64_t>(key_cache_block_stride_),
        static_cast<int64_t>(key_cache_page_stride_),
        static_cast<int64_t>(key_cache_head_stride_),
        static_cast<int64_t>(value_cache_block_stride_),
        static_cast<int64_t>(value_cache_page_stride_),
        static_cast<int64_t>(value_cache_head_stride_), slot_is_i32,
        static_cast<aclrtStream>(stream_));
    if (status != 0) {
      throw std::runtime_error(
          "NineToothed Ascend ReshapeAndCacheFlash launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_RESHAPE_AND_CACHE_FLASH_H_
