#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_

#include <cstddef>
#include <cstdint>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/flash_attn_with_kvcache/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxFlashAttnWithKvcacheTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr const char* kName = "metax";
  static constexpr bool kAllowKv2 = false;
  static constexpr bool kCheckDecodeAligned16 = true;
  static constexpr bool kCheckDecodeInt32 = true;
  static constexpr bool kCheckBoundFitsTable = true;
  static constexpr ninetoothed::VisionAttnMode kVisionMode =
      ninetoothed::VisionAttnMode::kNone;

  static bool decode_bound_ok(int64_t, int64_t, int64_t) { return true; }

  static int64_t select_splits(int64_t batch, int64_t bound,
                               int64_t table_pitch) {
    const int64_t eff_bound = (bound > 0) ? bound : table_pitch * 256;
    if (batch >= 8) {
      if (eff_bound <= 256) {
        return 4;
      }
      if (eff_bound <= 1536) {
        return 8;
      }
      return 16;
    }
    return (eff_bound > 256) ? 16 : 4;
  }

  static float* scratch(void* stream, std::size_t needed_floats) {
    return static_cast<float*>(::ninetoothed::metax::metax_scratch(
        stream, needed_floats * sizeof(float)));
  }

  static ninetoothed::TritonKernelFn<View> split_bf16(int64_t, int64_t splits) {
    if (splits == 16) {
      return ::ninetoothed::metax::nt_metax_decode_split_s16_bf16;
    }
    if (splits == 8) {
      return ::ninetoothed::metax::nt_metax_decode_split_s8_bf16;
    }
    return ::ninetoothed::metax::nt_metax_decode_split_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> split_fp16(int64_t, int64_t splits) {
    if (splits == 16) {
      return ::ninetoothed::metax::nt_metax_decode_split_s16_fp16;
    }
    if (splits == 8) {
      return ::ninetoothed::metax::nt_metax_decode_split_s8_fp16;
    }
    return ::ninetoothed::metax::nt_metax_decode_split_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> merge_bf16(int64_t splits) {
    if (splits == 16) {
      return ::ninetoothed::metax::nt_metax_decode_merge_s16_bf16;
    }
    if (splits == 8) {
      return ::ninetoothed::metax::nt_metax_decode_merge_s8_bf16;
    }
    return ::ninetoothed::metax::nt_metax_decode_merge_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> merge_fp16(int64_t splits) {
    if (splits == 16) {
      return ::ninetoothed::metax::nt_metax_decode_merge_s16_fp16;
    }
    if (splits == 8) {
      return ::ninetoothed::metax::nt_metax_decode_merge_s8_fp16;
    }
    return ::ninetoothed::metax::nt_metax_decode_merge_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> vision_bf16() { return nullptr; }
  static ninetoothed::TritonKernelFn<View> vision_fp16() { return nullptr; }
};

}  // namespace detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMetax, 9>
    : public ninetoothed::FlashAttnWithKvcacheDispatch<
          detail::MetaxFlashAttnWithKvcacheTraits> {
 public:
  using FlashAttnWithKvcacheDispatch::FlashAttnWithKvcacheDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_
