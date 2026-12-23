#pragma once

#include <cstdint>
#include <optional>

#include "base/causal_conv1d.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<CausalConv1d, Device::Type::kMetax, 9> : public CausalConv1d {
 public:
  using CausalConv1d::CausalConv1d;

  using CausalConv1d::operator();

  bool capture_safe() const override {
    return !metadata_[4].has_value() ||
           (metadata_[0]->size(0) == 1 && metadata_[0]->size(1) == requests_);
  }

  static bool supports(const Tensor qkv, const Tensor weight, Tensor conv_state,
                       const std::optional<Tensor> bias,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_conv_state) {
    using namespace metax_nt;
    if (final_conv_state.has_value() || !initial_state_indices.has_value() ||
        !final_state_indices.has_value()) {
      return false;
    }
    if (qkv.device().type() != Device::Type::kMetax ||
        qkv.device() != weight.device() ||
        qkv.device() != conv_state.device() || qkv.device() != out.device() ||
        !is_supported_dtype(qkv.dtype()) || weight.dtype() != qkv.dtype() ||
        conv_state.dtype() != qkv.dtype() || out.dtype() != qkv.dtype()) {
      return false;
    }
    if (qkv.ndim() != 3 || out.shape() != qkv.shape() || weight.ndim() != 3 ||
        weight.size(1) != 1 || weight.size(2) != 4 || conv_state.ndim() != 3 ||
        conv_state.size(2) != 3 || !weight.IsContiguous() ||
        !conv_state.IsContiguous() || qkv.strides()[2] != 1 ||
        out.strides()[2] != 1 || qkv.size(2) % 16 != 0) {
      return false;
    }
    if (!is_aligned_16(qkv) || !is_aligned_16(weight) ||
        !is_aligned_16(conv_state) || !is_aligned_16(out)) {
      return false;
    }
    if (bias.has_value() &&
        (bias->device() != qkv.device() || bias->dtype() != qkv.dtype() ||
         !bias->IsContiguous() || !is_aligned_16(*bias))) {
      return false;
    }
    if (initial_state_indices->dtype() != DataType::kInt32 ||
        final_state_indices->dtype() != DataType::kInt32 ||
        !initial_state_indices->IsContiguous() ||
        !final_state_indices->IsContiguous()) {
      return false;
    }
    if (cu_seqlens.has_value()) {
      return qkv.size(0) == 1 && qkv.strides()[1] % 16 == 0 &&
             out.strides()[1] % 16 == 0 &&
             cu_seqlens->dtype() == DataType::kInt32 &&
             cu_seqlens->IsContiguous() && cu_seqlens->numel() >= 2;
    }
    return qkv.size(1) == 1 && qkv.size(0) >= 1 &&
           qkv.strides()[0] % 16 == 0 && out.strides()[0] % 16 == 0;
  }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor>) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t channels = dim(qkv, 2);
    const int64_t has_bias = bias.has_value() ? 1 : 0;
    const void* bias_ptr = bias.has_value() ? bias->data() : qkv.data();
    const int64_t b_req =
        cu_seqlens.has_value()
            ? static_cast<int64_t>(cu_seqlens->numel()) - 1
            : dim(qkv, 0);
    const int64_t total_tokens = dim(qkv, 1);

    if (!cu_seqlens.has_value() || total_tokens == b_req) {
      const int64_t qkv_s0 =
          cu_seqlens.has_value() ? qkv.strides()[1] : qkv.strides()[0];
      const int64_t out_s0 =
          cu_seqlens.has_value() ? out.strides()[1] : out.strides()[0];
      const uint64_t grid =
          static_cast<uint64_t>(b_req) * div_up(channels, 256);
      launch_by_dtype(nt_metax_conv1d_decode_bf16, nt_metax_conv1d_decode_fp16,
                      qkv, grid, stream_,
                      {ptr_arg(qkv.data()), ptr_arg(weight.data()),
                       ptr_arg(conv_state.data()), ptr_arg(bias_ptr),
                       ptr_arg(initial_state_indices->data()),
                       ptr_arg(final_state_indices->data()),
                       ptr_arg(out.data()), Arg{&b_req}, Arg{&channels},
                       Arg{&qkv_s0}, Arg{&out_s0}, Arg{&has_bias}});
      return;
    }

    const int64_t c_cap = total_tokens / 64 + b_req;
    const int64_t qkv_s1 = qkv.strides()[1];
    const int64_t out_s1 = out.strides()[1];

    const std::size_t off_bytes =
        align_up(static_cast<std::size_t>(b_req + 1) * sizeof(int32_t));
    const std::size_t idx_bytes =
        align_up(static_cast<std::size_t>(c_cap) * sizeof(int32_t));
    auto* scratch = static_cast<uint8_t*>(
        metax_scratch(stream_, off_bytes + 2 * idx_bytes));
    void* chunk_offsets = scratch;
    void* chunk_req = scratch + off_bytes;
    void* chunk_local = scratch + off_bytes + idx_bytes;

    launch_raw(nt_metax_gdn_chunk_meta, 1, stream_,
               {ptr_arg(cu_seqlens->data()), ptr_arg(chunk_offsets),
                ptr_arg(chunk_req), ptr_arg(chunk_local), Arg{&b_req}});

    const uint64_t pf_grid =
        static_cast<uint64_t>(c_cap) * div_up(channels, 128);
    launch_by_dtype(
        nt_metax_conv1d_prefill_bf16, nt_metax_conv1d_prefill_fp16, qkv,
        pf_grid, stream_,
        {ptr_arg(qkv.data()), ptr_arg(weight.data()),
         ptr_arg(conv_state.data()), ptr_arg(bias_ptr),
         ptr_arg(cu_seqlens->data()), ptr_arg(initial_state_indices->data()),
         ptr_arg(chunk_offsets), ptr_arg(chunk_req), ptr_arg(chunk_local),
         ptr_arg(out.data()), Arg{&b_req}, Arg{&channels}, Arg{&qkv_s1},
         Arg{&out_s1}, Arg{&has_bias}});

    const uint64_t st_grid =
        static_cast<uint64_t>(b_req) * div_up(channels, 256);
    launch_by_dtype(
        nt_metax_conv1d_state_update_bf16, nt_metax_conv1d_state_update_fp16,
        qkv, st_grid, stream_,
        {ptr_arg(qkv.data()), ptr_arg(conv_state.data()),
         ptr_arg(cu_seqlens->data()), ptr_arg(initial_state_indices->data()),
         ptr_arg(final_state_indices->data()), Arg{&b_req}, Arg{&channels},
         Arg{&qkv_s1}});
  }
};

}  // namespace infini::ops
