#ifndef INFINI_OPS_NINETOOTHED_OPS_CAUSAL_CONV1D_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_CAUSAL_CONV1D_DISPATCH_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "base/causal_conv1d.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Backend>
class CausalConv1dDispatch : public CausalConv1d {
 public:
  using CausalConv1d::operator();

  CausalConv1dDispatch(const Tensor qkv, const Tensor weight, Tensor conv_state,
                       const std::optional<Tensor> bias,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_conv_state)
      : CausalConv1d(qkv, weight, conv_state, bias, cu_seqlens,
                     initial_state_indices, final_state_indices, out,
                     final_conv_state),
        capture_safe_(
            !cu_seqlens.has_value() ||
            (qkv.size(0) == 1 &&
             qkv.size(1) == static_cast<size_t>(cu_seqlens->numel() - 1))) {}

  bool capture_safe() const override { return capture_safe_; }

  static bool supports(const Tensor qkv, const Tensor weight, Tensor conv_state,
                       const std::optional<Tensor> bias,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_conv_state) {
    if (final_conv_state.has_value() || !initial_state_indices.has_value() ||
        !final_state_indices.has_value()) {
      return false;
    }
    if (!all_on_device(Backend::kDevice, qkv, weight, conv_state, out) ||
        !all_same_dtype(qkv, weight, conv_state, out) ||
        !all_aligned_16(qkv, weight, conv_state, out) ||
        !all_contiguous(weight, conv_state) ||
        !all_i32_contig(*initial_state_indices, *final_state_indices)) {
      return false;
    }
    if (qkv.ndim() != 3 || out.shape() != qkv.shape() || weight.ndim() != 3 ||
        weight.size(1) != 1 || weight.size(2) != 4 || conv_state.ndim() != 3 ||
        conv_state.size(2) != 3 || qkv.strides()[2] != 1 ||
        out.strides()[2] != 1 || qkv.size(2) % 16 != 0) {
      return false;
    }
    if (bias.has_value() &&
        (bias->device() != qkv.device() || bias->dtype() != qkv.dtype() ||
         !bias->IsContiguous() || !is_aligned_16(*bias))) {
      return false;
    }
    if (cu_seqlens.has_value()) {
      return qkv.size(0) == 1 && qkv.strides()[1] % 16 == 0 &&
             out.strides()[1] % 16 == 0 && is_i32_contig(*cu_seqlens) &&
             cu_seqlens->numel() >= 2;
    }
    return qkv.size(1) == 1 && qkv.size(0) >= 1 && qkv.strides()[0] % 16 == 0 &&
           out.strides()[0] % 16 == 0;
  }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor>) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t channels = dim(qkv, 2);
    const int64_t has_bias = bias.has_value() ? 1 : 0;
    const void* bias_ptr = bias.has_value() ? bias->data() : qkv.data();
    const int64_t b_req = cu_seqlens.has_value()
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
      launch_by_dtype<View>(
          Backend::kDecodeBf16, Backend::kDecodeFp16, qkv, grid, stream_,
          {ptr_arg<View>(qkv.data()), ptr_arg<View>(weight.data()),
           ptr_arg<View>(conv_state.data()), ptr_arg<View>(bias_ptr),
           ptr_arg<View>(initial_state_indices->data()),
           ptr_arg<View>(final_state_indices->data()),
           ptr_arg<View>(out.data()), Arg{&b_req}, Arg{&channels}, Arg{&qkv_s0},
           Arg{&out_s0}, Arg{&has_bias}});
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
        Backend::scratch(stream_, off_bytes + 2 * idx_bytes));
    void* chunk_offsets = scratch;
    void* chunk_req = scratch + off_bytes;
    void* chunk_local = scratch + off_bytes + idx_bytes;

    launch_raw<View>(
        Backend::kChunkMeta, 1, stream_,
        {ptr_arg<View>(cu_seqlens->data()), ptr_arg<View>(chunk_offsets),
         ptr_arg<View>(chunk_req), ptr_arg<View>(chunk_local), Arg{&b_req}});

    const uint64_t pf_grid =
        static_cast<uint64_t>(c_cap) * div_up(channels, 128);
    launch_by_dtype<View>(
        Backend::kPrefillBf16, Backend::kPrefillFp16, qkv, pf_grid, stream_,
        {ptr_arg<View>(qkv.data()), ptr_arg<View>(weight.data()),
         ptr_arg<View>(conv_state.data()), ptr_arg<View>(bias_ptr),
         ptr_arg<View>(cu_seqlens->data()),
         ptr_arg<View>(initial_state_indices->data()),
         ptr_arg<View>(chunk_offsets), ptr_arg<View>(chunk_req),
         ptr_arg<View>(chunk_local), ptr_arg<View>(out.data()), Arg{&b_req},
         Arg{&channels}, Arg{&qkv_s1}, Arg{&out_s1}, Arg{&has_bias}});

    const uint64_t st_grid =
        static_cast<uint64_t>(b_req) * div_up(channels, 256);
    launch_by_dtype<View>(
        Backend::kStateUpdateBf16, Backend::kStateUpdateFp16, qkv, st_grid,
        stream_,
        {ptr_arg<View>(qkv.data()), ptr_arg<View>(conv_state.data()),
         ptr_arg<View>(cu_seqlens->data()),
         ptr_arg<View>(initial_state_indices->data()),
         ptr_arg<View>(final_state_indices->data()), Arg{&b_req},
         Arg{&channels}, Arg{&qkv_s1}});
  }

 private:
  bool capture_safe_ = false;
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_CAUSAL_CONV1D_DISPATCH_H_
