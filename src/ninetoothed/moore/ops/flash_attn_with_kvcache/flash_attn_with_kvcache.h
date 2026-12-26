#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_

#include <cstddef>
#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/flash_attn_with_kvcache/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFlashAttnWithKvcacheTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr const char* kName = "moore";
  static constexpr bool kAllowKv2 = false;
  static constexpr bool kCheckDecodeAligned16 = false;
  static constexpr bool kCheckDecodeInt32 = true;
  static constexpr bool kCheckBoundFitsTable = true;
  static constexpr ninetoothed::VisionAttnMode kVisionMode =
      ninetoothed::VisionAttnMode::kWmma128;

  static bool decode_bound_ok(int64_t batch, int64_t bound,
                              int64_t table_pitch) {
    return (batch <= 4 && (bound == 0 || bound >= 64)) ||
           (batch > 4 && (bound >= 128 || (bound == 0 && table_pitch >= 2)));
  }

  static int64_t select_splits(int64_t batch, int64_t bound,
                               int64_t table_pitch) {
    if (batch > 4) {
      const int64_t eff_bound = (bound > 0) ? bound : table_pitch * 256;
      return (eff_bound >= 512) ? 8 : 4;
    }
    return (bound == 0 || bound >= 512) ? 16 : 4;
  }

  static float* scratch(void* stream, std::size_t needed_floats) {
    return static_cast<float*>(::ninetoothed::moore::moore_scratch(
        stream, needed_floats * sizeof(float)));
  }

  static ninetoothed::TritonKernelFn<View> split_bf16(int64_t, int64_t splits) {
    if (splits == 16) {
      return ::ninetoothed::moore::nt_moore_decode_split_s16_bf16;
    }
    if (splits == 8) {
      return ::ninetoothed::moore::nt_moore_decode_split_s8_bf16;
    }
    return ::ninetoothed::moore::nt_moore_decode_split_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> split_fp16(int64_t, int64_t splits) {
    if (splits == 16) {
      return ::ninetoothed::moore::nt_moore_decode_split_s16_fp16;
    }
    if (splits == 8) {
      return ::ninetoothed::moore::nt_moore_decode_split_s8_fp16;
    }
    return ::ninetoothed::moore::nt_moore_decode_split_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> merge_bf16(int64_t splits) {
    if (splits == 16) {
      return ::ninetoothed::moore::nt_moore_decode_merge_s16_bf16;
    }
    if (splits == 8) {
      return ::ninetoothed::moore::nt_moore_decode_merge_s8_bf16;
    }
    return ::ninetoothed::moore::nt_moore_decode_merge_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> merge_fp16(int64_t splits) {
    if (splits == 16) {
      return ::ninetoothed::moore::nt_moore_decode_merge_s16_fp16;
    }
    if (splits == 8) {
      return ::ninetoothed::moore::nt_moore_decode_merge_s8_fp16;
    }
    return ::ninetoothed::moore::nt_moore_decode_merge_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> vision_bf16() {
    return ::ninetoothed::moore::nt_moore_vision_dense_bf16;
  }
  static ninetoothed::TritonKernelFn<View> vision_fp16() {
    return ::ninetoothed::moore::nt_moore_vision_dense_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMoore, 9>
    : public ninetoothed::FlashAttnWithKvcacheDispatch<
          detail::MooreFlashAttnWithKvcacheTraits> {
 public:
  using FlashAttnWithKvcacheDispatch::FlashAttnWithKvcacheDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_
