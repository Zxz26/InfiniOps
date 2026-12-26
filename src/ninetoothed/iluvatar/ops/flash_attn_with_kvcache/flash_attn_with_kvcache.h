#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_

#include <cstddef>
#include <cstdint>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/flash_attn_with_kvcache/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFlashAttnWithKvcacheTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr const char* kName = "iluvatar";
  static constexpr bool kAllowKv2 = true;
  static constexpr bool kCheckDecodeAligned16 = false;
  static constexpr bool kCheckDecodeInt32 = false;
  static constexpr bool kCheckBoundFitsTable = false;
  static constexpr ninetoothed::VisionAttnMode kVisionMode =
      ninetoothed::VisionAttnMode::kDeclarative64;

  static bool decode_bound_ok(int64_t, int64_t bound, int64_t) {
    return bound == 0 || bound >= 32;
  }

  static int64_t select_splits(int64_t batch, int64_t bound,
                               int64_t table_pitch) {
    if (batch <= 4) {
      const int64_t eff_bound = (bound > 0) ? bound : table_pitch * 256;
      return (eff_bound >= 512) ? 16 : 4;
    }
    return 4;
  }

  static float* scratch(void* stream, std::size_t needed_floats) {
    return static_cast<float*>(::ninetoothed::iluvatar::iluvatar_scratch(
        stream, needed_floats * sizeof(float)));
  }

  static ninetoothed::TritonKernelFn<View> split_bf16(int64_t kv_heads,
                                                      int64_t splits) {
    const bool s16 = (splits == 16);
    if (kv_heads == 2) {
      return s16 ? ::ninetoothed::iluvatar::
                       nt_iluvatar_decode_split_kv2_s16_bf16
                 : ::ninetoothed::iluvatar::
                       nt_iluvatar_decode_split_kv2_s4_bf16;
    }
    return s16 ? ::ninetoothed::iluvatar::nt_iluvatar_decode_split_kv4_s16_bf16
               : ::ninetoothed::iluvatar::nt_iluvatar_decode_split_kv4_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> split_fp16(int64_t kv_heads,
                                                      int64_t splits) {
    const bool s16 = (splits == 16);
    if (kv_heads == 2) {
      return s16 ? ::ninetoothed::iluvatar::
                       nt_iluvatar_decode_split_kv2_s16_fp16
                 : ::ninetoothed::iluvatar::
                       nt_iluvatar_decode_split_kv2_s4_fp16;
    }
    return s16 ? ::ninetoothed::iluvatar::nt_iluvatar_decode_split_kv4_s16_fp16
               : ::ninetoothed::iluvatar::nt_iluvatar_decode_split_kv4_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> merge_bf16(int64_t splits) {
    return (splits == 16)
               ? ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_s16_bf16
               : ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> merge_fp16(int64_t splits) {
    return (splits == 16)
               ? ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_s16_fp16
               : ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> vision_bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_vision_bf16;
  }
  static ninetoothed::TritonKernelFn<View> vision_fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_vision_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kIluvatar, 9>
    : public ninetoothed::FlashAttnWithKvcacheDispatch<
          detail::IluvatarFlashAttnWithKvcacheTraits> {
 public:
  using FlashAttnWithKvcacheDispatch::FlashAttnWithKvcacheDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_
