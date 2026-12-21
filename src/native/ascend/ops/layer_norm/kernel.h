#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_layer_norm.h"
#include "base/layer_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float eps,
                       const Tensor out) {
    if (input.ndim() < 1 || input.shape() != out.shape() ||
        input.size(-1) == 0) {
      return false;
    }
    if (input.device() != weight.device() || input.device() != out.device()) {
      return false;
    }
    if (weight.ndim() != 1 || weight.size(0) != input.size(-1)) return false;
    if (!IsSupportedDtype(input.dtype()) || input.dtype() != out.dtype() ||
        input.dtype() != weight.dtype()) {
      return false;
    }
    if (bias.has_value()) {
      if (bias->device() != input.device() || bias->ndim() != 1 ||
          bias->size(0) != weight.size(0) || bias->dtype() != weight.dtype()) {
        return false;
      }
    }
    if (!std::isfinite(eps) || eps < 0.0f) return false;
    if (out.HasBroadcastDim()) return false;
    return true;
  }

  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out),
        has_bias_(bias.has_value()),
        output_size_(out.numel()),
        norm_shape_{static_cast<int64_t>(weight.size(0))},
        in_cache_(input),
        weight_cache_(weight),
        out_cache_(out) {
    if (has_bias_) {
      bias_cache_ = ascend::AclTensorCache(*bias);
    }
    norm_shape_arr_ = aclCreateIntArray(norm_shape_.data(), norm_shape_.size());
    if (!norm_shape_arr_) {
      throw std::runtime_error("LayerNorm: aclCreateIntArray failed");
    }

    // Use FP32 scratch buffers for `meanOut` and `rstdOut` with shape `[d0,
    // ..., d_{r-2}, 1]`. The CANN `aclnnLayerNorm` API requires both outputs to
    // be non-null with a trailing dimension of one.
    stat_shape_.assign(input.shape().begin(), input.shape().end());
    stat_shape_.back() = 1;
    stat_strides_.resize(stat_shape_.size());
    int64_t stride = 1;
    for (int64_t i = static_cast<int64_t>(stat_shape_.size()) - 1; i >= 0;
         --i) {
      stat_strides_[i] = stride;
      stride *= stat_shape_[i];
    }
    stat_elems_ = static_cast<uint64_t>(stride);
    stat_bytes_ = ((stat_elems_ * sizeof(float) + 255) / 256) * 256;

    mean_tensor_ = aclCreateTensor(
        stat_shape_.data(), static_cast<int64_t>(stat_shape_.size()), ACL_FLOAT,
        stat_strides_.data(), /*storageOffset=*/0, ACL_FORMAT_ND,
        stat_shape_.data(), static_cast<int64_t>(stat_shape_.size()), nullptr);
    rstd_tensor_ = aclCreateTensor(
        stat_shape_.data(), static_cast<int64_t>(stat_shape_.size()), ACL_FLOAT,
        stat_strides_.data(), /*storageOffset=*/0, ACL_FORMAT_ND,
        stat_shape_.data(), static_cast<int64_t>(stat_shape_.size()), nullptr);
    if (!mean_tensor_ || !rstd_tensor_) {
      throw std::runtime_error("LayerNorm: stat aclCreateTensor failed");
    }
  }

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;

    if (executor_) {
      in_cache_.release();
      weight_cache_.release();
      bias_cache_.release();
      out_cache_.release();
    } else {
      if (mean_tensor_) aclDestroyTensor(mean_tensor_);
      if (rstd_tensor_) aclDestroyTensor(rstd_tensor_);
    }
    if (norm_shape_arr_) aclDestroyIntArray(norm_shape_arr_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (output_size_ == 0) return;

    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_weight = weight_cache_.get(const_cast<void*>(weight.data()));
    aclTensor* t_bias =
        has_bias_ ? bias_cache_.get(const_cast<void*>(bias->data())) : nullptr;
    auto t_out = out_cache_.get(out.data());

    if (!executor_) {
      CheckStatus(
          aclnnLayerNormGetWorkspaceSize(
              t_in, norm_shape_arr_, t_weight, t_bias, static_cast<double>(eps),
              t_out, mean_tensor_, rstd_tensor_, &ws_size_, &executor_),
          "aclnnLayerNormGetWorkspaceSize");
      CheckStatus(aclSetAclOpExecutorRepeatable(executor_),
                  "aclnnLayerNorm aclSetAclOpExecutorRepeatable");
      ws_aligned_ = ((ws_size_ + 255) / 256) * 256;
      total_ws_size_ = ws_aligned_ + 2 * stat_bytes_;
    }

    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, total_ws_size_, "layer_norm");
    auto* base = static_cast<uint8_t*>(arena.buf);
    void* mean_data = base + ws_aligned_;
    void* rstd_data = base + ws_aligned_ + stat_bytes_;

    CheckStatus(aclSetRawTensorAddr(mean_tensor_, mean_data),
                "aclnnLayerNorm mean raw addr");
    CheckStatus(aclSetRawTensorAddr(rstd_tensor_, rstd_data),
                "aclnnLayerNorm rstd raw addr");

    CheckStatus(aclSetInputTensorAddr(executor_, 0, t_in,
                                      const_cast<void*>(input.data())),
                "aclnnLayerNorm input addr");
    CheckStatus(aclSetInputTensorAddr(executor_, 1, t_weight,
                                      const_cast<void*>(weight.data())),
                "aclnnLayerNorm weight addr");
    if (has_bias_) {
      CheckStatus(aclSetInputTensorAddr(executor_, 2, t_bias,
                                        const_cast<void*>(bias->data())),
                  "aclnnLayerNorm bias addr");
    }
    CheckStatus(aclSetOutputTensorAddr(executor_, 0, t_out, out.data()),
                "aclnnLayerNorm out addr");
    CheckStatus(aclSetOutputTensorAddr(executor_, 1, mean_tensor_, mean_data),
                "aclnnLayerNorm mean addr");
    CheckStatus(aclSetOutputTensorAddr(executor_, 2, rstd_tensor_, rstd_data),
                "aclnnLayerNorm rstd addr");

    CheckStatus(aclnnLayerNorm(arena.buf, ws_size_, executor_, stream),
                "aclnnLayerNorm");
  }

 private:
  static bool IsSupportedDtype(DataType dtype) {
    return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
           dtype == DataType::kFloat32;
  }

  static void CheckStatus(int64_t status, const char* op) {
    if (status != ACL_SUCCESS) {
      throw std::runtime_error(std::string(op) + " failed with ACL status " +
                               std::to_string(status));
    }
  }

  bool has_bias_{false};

  Tensor::Size output_size_{0};

  std::vector<int64_t> norm_shape_;

  std::vector<int64_t> stat_shape_;

  std::vector<int64_t> stat_strides_;

  uint64_t stat_elems_{0};

  uint64_t stat_bytes_{0};

  aclIntArray* norm_shape_arr_{nullptr};

  mutable ascend::AclTensorCache in_cache_;

  mutable ascend::AclTensorCache weight_cache_;

  mutable ascend::AclTensorCache bias_cache_;

  mutable ascend::AclTensorCache out_cache_;

  mutable aclTensor* mean_tensor_{nullptr};

  mutable aclTensor* rstd_tensor_{nullptr};

  mutable aclOpExecutor* executor_{nullptr};

  mutable uint64_t ws_size_{0};

  mutable uint64_t ws_aligned_{0};

  mutable uint64_t total_ws_size_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
