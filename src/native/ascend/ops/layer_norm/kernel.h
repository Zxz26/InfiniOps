#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_layer_norm.h"
#include "base/layer_norm.h"
#include "native/ascend/aclnn_helpers_.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float,
                       const Tensor out) {
    if (input.device().type() != Device::Type::kAscend) return false;
    if (input.ndim() < 1 || weight.ndim() != 1) return false;
    if (input.shape() != out.shape() || input.dtype() != out.dtype())
      return false;
    if (bias.has_value() && bias->shape() != weight.shape()) return false;
    return input.shape().back() == weight.shape()[0];
  }

  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out),
        in_cache_(input),
        weight_cache_(weight),
        out_cache_(out),
        has_bias_(bias.has_value()),
        norm_dim_(static_cast<int64_t>(input.shape().back())) {
    if (bias.has_value()) {
      bias_cache_ = ascend::AclTensorCache(*bias);
    }
    stat_shape_.reserve(input.ndim());
    for (size_t i = 0; i + 1 < input.ndim(); ++i) {
      stat_shape_.push_back(static_cast<int64_t>(input.size(i)));
    }
    stat_shape_.push_back(1);
    stat_elems_ = 1;
    for (int64_t d : stat_shape_) stat_elems_ *= static_cast<size_t>(d);
  }

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    weight_cache_.release();
    if (has_bias_) bias_cache_.release();
    out_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_w = weight_cache_.get(const_cast<void*>(weight.data()));
    aclTensor* t_b = bias.has_value()
                         ? bias_cache_.get(const_cast<void*>(bias->data()))
                         : nullptr;
    auto t_out = out_cache_.get(out.data());

    const size_t stat_bytes = stat_elems_ * sizeof(float);
    ascend::BumpArena temp(stream, ascend::AlignUp(stat_bytes) * 2,
                           "layer_norm_stats");
    void* mean_buf = temp.Alloc(stat_bytes);
    void* rstd_buf = temp.Alloc(stat_bytes);
    auto t_mean = ascend::MakeContigAclTensor(mean_buf, stat_shape_, ACL_FLOAT);
    auto t_rstd = ascend::MakeContigAclTensor(rstd_buf, stat_shape_, ACL_FLOAT);

    int64_t norm_dims[] = {norm_dim_};
    aclIntArray* norm_shape = aclCreateIntArray(norm_dims, 1);
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnLayerNormGetWorkspaceSize(
        t_in, norm_shape, t_w, t_b, static_cast<double>(eps), t_out,
        t_mean.get(), t_rstd.get(), &ws_size, &executor);
    aclDestroyIntArray(norm_shape);
    ascend::RequireAcl(ret, "aclnnLayerNormGetWorkspaceSize");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size);
    ascend::RequireAcl(aclnnLayerNorm(arena.buf, ws_size, executor, stream),
                       "aclnnLayerNorm");
  }

 private:
  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache weight_cache_;
  mutable ascend::AclTensorCache bias_cache_;
  mutable ascend::AclTensorCache out_cache_;
  bool has_bias_{false};
  int64_t norm_dim_{0};
  std::vector<int64_t> stat_shape_;
  size_t stat_elems_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
