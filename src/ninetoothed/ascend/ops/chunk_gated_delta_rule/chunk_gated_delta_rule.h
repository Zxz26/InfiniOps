#ifndef INFINI_OPS_NINETOOTHED_ASCEND_CHUNK_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_CHUNK_GATED_DELTA_RULE_H_

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "acl/acl.h"
#include "base/chunk_gated_delta_rule.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kAscend, 9>
    : public ChunkGatedDeltaRule {
 public:
  using ChunkGatedDeltaRule::ChunkGatedDeltaRule;
  using ChunkGatedDeltaRule::operator();

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> cu_seqlens,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state,
                       bool /*use_qk_l2norm*/, size_t chunk_size) {
    if (chunk_size == 0 || q.device().type() != Device::Type::kAscend) {
      return false;
    }
    const auto dt = q.dtype();
    if (dt != DataType::kBFloat16 && dt != DataType::kFloat16) return false;
    if (k.dtype() != dt || v.dtype() != dt || initial_state.dtype() != dt ||
        out.dtype() != dt) {
      return false;
    }
    if (g.dtype() != DataType::kFloat32 || beta.dtype() != DataType::kFloat32) {
      return false;
    }
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || out.ndim() != 4 ||
        g.ndim() != 3 || beta.ndim() != 3 || initial_state.ndim() != 4) {
      return false;
    }
    if (q.size(3) != 128 || k.size(3) != 128 || v.size(3) != 128 ||
        out.size(3) != 128 || initial_state.size(2) != 128 ||
        initial_state.size(3) != 128) {
      return false;
    }
    if (q.size(2) == 0 || v.size(2) % q.size(2) != 0) return false;
    if (q.stride(3) != 1 || k.stride(3) != 1 || v.stride(3) != 1 ||
        out.stride(3) != 1 || !initial_state.IsContiguous()) {
      return false;
    }
    if (final_state &&
        (final_state->device() != q.device() || final_state->dtype() != dt ||
         !final_state->IsContiguous())) {
      return false;
    }
    auto valid_idx = [&](const std::optional<Tensor>& idx) {
      if (!idx) return true;
      return idx->device() == q.device() && idx->ndim() == 1 &&
             idx->IsContiguous() &&
             (idx->dtype() == DataType::kInt32 ||
              idx->dtype() == DataType::kInt64);
    };
    if (!valid_idx(cu_seqlens) || !valid_idx(initial_state_indices) ||
        !valid_idx(final_state_indices)) {
      return false;
    }
    if (cu_seqlens && (q.size(0) != 1 || cu_seqlens->numel() < 2)) {
      return false;
    }
    const size_t reqs = cu_seqlens ? (cu_seqlens->numel() - 1) : q.size(0);
    if (!final_state && reqs > 1 && initial_state_indices &&
        final_state_indices &&
        initial_state_indices->data() != final_state_indices->data()) {
      return false;
    }
    return true;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state, bool use_qk_l2norm,
                  size_t /*chunk_size*/) const override {
    const int64_t requests = cu_seqlens
                                 ? static_cast<int64_t>(cu_seqlens->numel()) - 1
                                 : static_cast<int64_t>(q.size(0));
    const int64_t dense_seq_len = static_cast<int64_t>(q.size(1));
    const int64_t hk = static_cast<int64_t>(q.size(2));
    const int64_t hv = static_cast<int64_t>(v.size(2));
    if (requests == 0 || hv == 0) return;

    const auto launch = q.dtype() == DataType::kFloat16
                            ? launch_nt_ascend_chunk_gdr_fp16
                            : launch_nt_ascend_chunk_gdr_bf16;
    const int status = launch(
        reinterpret_cast<int64_t>(q.data()),
        reinterpret_cast<int64_t>(k.data()),
        reinterpret_cast<int64_t>(v.data()),
        reinterpret_cast<int64_t>(g.data()),
        reinterpret_cast<int64_t>(beta.data()),
        reinterpret_cast<int64_t>(initial_state.data()),
        cu_seqlens ? reinterpret_cast<int64_t>(cu_seqlens->data()) : 0,
        initial_state_indices
            ? reinterpret_cast<int64_t>(initial_state_indices->data())
            : 0,
        final_state_indices
            ? reinterpret_cast<int64_t>(final_state_indices->data())
            : 0,
        reinterpret_cast<int64_t>(out.data()),
        final_state ? reinterpret_cast<int64_t>(final_state->data()) : 0,
        requests, dense_seq_len, hv, hv / hk, static_cast<int64_t>(q.stride(0)),
        static_cast<int64_t>(q.stride(1)), static_cast<int64_t>(q.stride(2)),
        static_cast<int64_t>(k.stride(0)), static_cast<int64_t>(k.stride(1)),
        static_cast<int64_t>(k.stride(2)), static_cast<int64_t>(v.stride(0)),
        static_cast<int64_t>(v.stride(1)), static_cast<int64_t>(v.stride(2)),
        static_cast<int64_t>(g.stride(0)), static_cast<int64_t>(g.stride(1)),
        static_cast<int64_t>(g.stride(2)), static_cast<int64_t>(beta.stride(0)),
        static_cast<int64_t>(beta.stride(1)),
        static_cast<int64_t>(beta.stride(2)),
        static_cast<int64_t>(out.stride(0)),
        static_cast<int64_t>(out.stride(1)),
        static_cast<int64_t>(out.stride(2)), use_qk_l2norm ? 1 : 0,
        cu_seqlens ? 1 : 0,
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
        final_state ? 1 : 0, static_cast<aclrtStream>(stream_));
    if (status != 0) {
      throw std::runtime_error(
          "NineToothed Ascend ChunkGatedDeltaRule launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_CHUNK_GATED_DELTA_RULE_H_
