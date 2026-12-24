#ifndef INFINI_OPS_MOORE_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_
#define INFINI_OPS_MOORE_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "native/cuda/moore/ops/flash_attn_varlen_func/paged.h"

namespace infini::ops {

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMoore>
    : public FlashAttnVarlenFunc {
 public:
  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<Tensor> block_table,
                  const int64_t max_seqlen_q, const int64_t max_seqlen_k,
                  const double dropout_p,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool deterministic, const bool return_attn_probs,
                  Tensor out, std::optional<Tensor> softmax_lse,
                  std::optional<Tensor> s_dmask) const override {
    if (!block_table.has_value()) {
      throw std::invalid_argument(
          "Moore native FlashAttnVarlenFunc requires block_table");
    }
    const auto head_dim = q_shape_[2];
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
      throw std::invalid_argument(
          "Moore native FlashAttnVarlenFunc supports head_dim 64/128/256");
    }
    if (!causal || window_size[0] != -1 || window_size[1] != -1 ||
        dropout_p != 0.0 || softcap != 0.0 || return_attn_probs ||
        softmax_lse.has_value() || s_dmask.has_value()) {
      throw std::invalid_argument(
          "Moore native FlashAttnVarlenFunc supports causal paged inference");
    }
    if (alibi_slopes.has_value() && alibi_slopes_shape_.size() != 1) {
      throw std::invalid_argument(
          "Moore native FlashAttnVarlenFunc requires 1-D ALiBi slopes");
    }
    (void)max_seqlen_k;
    (void)deterministic;

    MoorePagedFlashAttnVarlenParams params{};
    params.out = out.data();
    params.q = q.data();
    params.k_cache = k.data();
    params.v_cache = v.data();
    params.block_table = static_cast<const int32_t*>(block_table->data());
    params.cu_seqlens_q = static_cast<const int32_t*>(cu_seqlens_q.data());
    params.cu_seqlens_k = static_cast<const int32_t*>(cu_seqlens_k.data());
    params.alibi_slopes = alibi_slopes.has_value()
                              ? static_cast<const float*>(alibi_slopes->data())
                              : nullptr;
    params.dtype = q_dtype_;
    params.total_q_tokens = q_shape_[0];
    params.num_heads = q_shape_[1];
    params.num_kv_heads = k_shape_[2];
    params.num_seqs = block_table_shape_[0];
    params.head_size = head_dim;
    params.page_size = k_shape_[1];
    params.max_num_blocks_per_seq = block_table_shape_[1];
    params.max_seqlen_q = max_seqlen_q;
    params.block_table_batch_stride = block_table_strides_[0];
    params.q_stride = q_strides_[0];
    params.q_head_stride = q_strides_[1];
    params.k_cache_block_stride = k_strides_[0];
    params.k_cache_slot_stride = k_strides_[1];
    params.k_cache_head_stride = k_strides_[2];
    params.v_cache_block_stride = v_strides_[0];
    params.v_cache_slot_stride = v_strides_[1];
    params.v_cache_head_stride = v_strides_[2];
    params.out_stride = out_strides_[0];
    params.out_head_stride = out_strides_[1];
    params.scale = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));
    params.stream = stream_;

    LaunchMoorePagedFlashAttnVarlenFunc(params);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MOORE_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_
