#ifndef INFINI_OPS_NINETOOTHED_ASCEND_CAUSAL_CONV1D_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_CAUSAL_CONV1D_H_

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "acl/acl.h"
#include "base/causal_conv1d.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<CausalConv1d, Device::Type::kAscend, 9> : public CausalConv1d {
 public:
  using CausalConv1d::CausalConv1d;
  using CausalConv1d::operator();

  static bool supports(const Tensor qkv, const Tensor weight, Tensor conv_state,
                       const std::optional<Tensor> bias,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_conv_state) {
    if (qkv.device().type() != Device::Type::kAscend) return false;
    const auto dt = qkv.dtype();
    if (dt != DataType::kBFloat16 && dt != DataType::kFloat16) return false;
    if (weight.dtype() != dt || conv_state.dtype() != dt || out.dtype() != dt) {
      return false;
    }
    if (qkv.ndim() != 3 || out.shape() != qkv.shape() || weight.ndim() != 3 ||
        weight.size(1) != 1 || weight.size(2) != 4 || conv_state.ndim() != 3 ||
        conv_state.size(2) != 3) {
      return false;
    }
    if (qkv.size(2) == 0 || qkv.stride(2) != 1 || out.stride(2) != 1) {
      return false;
    }
    if (!weight.IsContiguous() || !conv_state.IsContiguous()) return false;
    if (bias && (bias->device() != qkv.device() || bias->dtype() != dt ||
                 !bias->IsContiguous())) {
      return false;
    }
    if (final_conv_state && (final_conv_state->device() != qkv.device() ||
                             final_conv_state->dtype() != dt ||
                             !final_conv_state->IsContiguous())) {
      return false;
    }
    auto valid_idx = [&](const std::optional<Tensor>& idx) {
      if (!idx) return true;
      return idx->device() == qkv.device() && idx->ndim() == 1 &&
             idx->IsContiguous() &&
             (idx->dtype() == DataType::kInt32 ||
              idx->dtype() == DataType::kInt64);
    };
    if (!valid_idx(cu_seqlens) || !valid_idx(initial_state_indices) ||
        !valid_idx(final_state_indices)) {
      return false;
    }
    const size_t reqs = cu_seqlens ? (cu_seqlens->numel() - 1) : qkv.size(0);
    // Avoid cross-request read/write aliasing on conv_state in multi-req mode.
    if (!final_conv_state && reqs > 1 && initial_state_indices &&
        final_state_indices &&
        initial_state_indices->data() != final_state_indices->data()) {
      return false;
    }
    return true;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    const int64_t requests = cu_seqlens
                                 ? static_cast<int64_t>(cu_seqlens->numel()) - 1
                                 : static_cast<int64_t>(qkv.size(0));
    const int64_t dense_seq_len = static_cast<int64_t>(qkv.size(1));
    const int64_t channels = static_cast<int64_t>(qkv.size(2));
    if (requests == 0 || channels == 0) return;

    const auto launch = qkv.dtype() == DataType::kFloat16
                            ? launch_nt_ascend_causal_conv1d_fp16
                            : launch_nt_ascend_causal_conv1d_bf16;
    const int status = launch(
        reinterpret_cast<int64_t>(qkv.data()),
        reinterpret_cast<int64_t>(weight.data()),
        reinterpret_cast<int64_t>(conv_state.data()),
        bias ? reinterpret_cast<int64_t>(bias->data()) : 0,
        cu_seqlens ? reinterpret_cast<int64_t>(cu_seqlens->data()) : 0,
        initial_state_indices
            ? reinterpret_cast<int64_t>(initial_state_indices->data())
            : 0,
        final_state_indices
            ? reinterpret_cast<int64_t>(final_state_indices->data())
            : 0,
        reinterpret_cast<int64_t>(out.data()),
        final_conv_state ? reinterpret_cast<int64_t>(final_conv_state->data())
                         : 0,
        requests, dense_seq_len, channels, static_cast<int64_t>(qkv.stride(0)),
        static_cast<int64_t>(qkv.stride(1)),
        static_cast<int64_t>(out.stride(0)),
        static_cast<int64_t>(out.stride(1)), bias ? 1 : 0, cu_seqlens ? 1 : 0,
        (cu_seqlens && cu_seqlens->dtype() == DataType::kInt32) ? 1 : 0,
        initial_state_indices ? 1 : 0,
        (initial_state_indices &&
         initial_state_indices->dtype() == DataType::kInt32)
            ? 1
            : 0,
        final_state_indices ? 1 : 0,
        (final_state_indices &&
         final_state_indices->dtype() == DataType::kInt32)
            ? 1
            : 0,
        final_conv_state ? 1 : 0, static_cast<aclrtStream>(stream_));
    if (status != 0) {
      throw std::runtime_error("NineToothed Ascend CausalConv1d launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_CAUSAL_CONV1D_H_
