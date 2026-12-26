#ifndef INFINI_OPS_NINETOOTHED_OPS_RESHAPE_AND_CACHE_FLASH_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_RESHAPE_AND_CACHE_FLASH_DISPATCH_H_

#include <algorithm>
#include <cstdint>
#include <string>

#include "base/reshape_and_cache_flash.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Traits>
class ReshapeAndCacheFlashDispatch : public ReshapeAndCacheFlash {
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
    if (!all_on_device(Traits::kDevice, key, value, slot_mapping, key_cache,
                       value_cache) ||
        !all_same_dtype(key, value, key_cache, value_cache) ||
        !all_aligned_16(key, value, key_cache, value_cache) ||
        !all_contiguous(key_cache, value_cache)) {
      return false;
    }
    if (key.shape() != value.shape() || key.size(2) != 128 ||
        key_cache.size(1) != 256) {
      return false;
    }
    if (key.stride(1) != 128 || value.stride(1) != 128) {
      return false;
    }
    const int64_t num_tokens = dim(slot_mapping, 0);
    if (num_tokens > 1 &&
        (key.stride(0) % 16 != 0 || value.stride(0) % 16 != 0)) {
      return false;
    }
    return true;
  }

  void operator()(const Tensor key, const Tensor value,
                  const Tensor slot_mapping, const Tensor /*k_scale*/,
                  const Tensor /*v_scale*/,
                  const std::string /*kv_cache_dtype*/, Tensor key_cache,
                  Tensor value_cache) const override {
    if (num_tokens_ == 0) {
      return;
    }
    using Arg = TritonArg<typename Traits::View>;

    const int64_t tokens = static_cast<int64_t>(num_tokens_);
    const int64_t heads = static_cast<int64_t>(num_heads_);
    const int64_t k_stride = static_cast<int64_t>(key_token_stride_);
    const int64_t v_stride = static_cast<int64_t>(value_token_stride_);
    const int64_t total_slots = dim(key_cache, 0) * dim(key_cache, 1);
    const int64_t grid_rows = tokens * heads;
    // Keep the view row bound >= grid_rows so the Triton emitter's program
    // mask never suppresses stores when num_tokens > total_slots with -1 pads;
    // the kernel itself guards `0 <= slot < total_slots`.
    const int64_t view_rows = std::max(total_slots, tokens) * heads;

    launch_by_dtype<typename Traits::View>(
        Traits::bf16(), Traits::fp16(), key, static_cast<uint64_t>(grid_rows),
        stream_,
        {Arg{key.data(), {grid_rows, 128}, {0, 0}},
         Arg{value.data(), {grid_rows, 128}, {0, 0}},
         Arg{slot_mapping.data(), {grid_rows, 128}, {0, 0}},
         Arg{key_cache.data(), {view_rows, 128}, {128, 1}},
         Arg{value_cache.data(), {view_rows, 128}, {128, 1}}, Arg{&heads},
         Arg{&k_stride}, Arg{&v_stride}, Arg{&total_slots}});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_RESHAPE_AND_CACHE_FLASH_DISPATCH_H_
