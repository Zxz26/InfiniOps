#ifndef INFINI_OPS_ASCEND_GELU_KERNEL_H_
#define INFINI_OPS_ASCEND_GELU_KERNEL_H_

#include <cstdint>
#include <stdexcept>
#include <string>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_gelu_v2.h"
#include "base/gelu.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kAscend> : public Gelu {
 public:
  static bool supports(const Tensor input, const std::string approximate,
                       const Tensor out) {
    return input.device() == out.device() && input.shape() == out.shape() &&
           input.dtype() == out.dtype() && IsSupportedDtype(input.dtype()) &&
           (approximate == "none" || approximate == "tanh") &&
           !out.HasBroadcastDim();
  }

  Operator(const Tensor input, const std::string approximate, Tensor out)
      : Gelu(input, approximate, out),
        approx_mode_(approximate == "tanh" ? 1 : 0),
        in_cache_(input),
        out_cache_(out) {}

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;

    in_cache_.release();
    out_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    const int64_t mode = approximate == "tanh" ? 1 : 0;
    if (mode != approx_mode_) {
      throw std::invalid_argument(
          "`Gelu`: approximate mode changed after descriptor creation");
    }
    if (output_size_ == 0) return;

    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_out = out_cache_.get(out.data());

    if (!executor_) {
      CheckStatus(aclnnGeluV2GetWorkspaceSize(t_in, approx_mode_, t_out,
                                              &ws_size_, &executor_),
                  "aclnnGeluV2GetWorkspaceSize");
      CheckStatus(aclSetAclOpExecutorRepeatable(executor_),
                  "aclnnGeluV2 aclSetAclOpExecutorRepeatable");
    } else {
      CheckStatus(aclSetInputTensorAddr(executor_, 0, t_in,
                                        const_cast<void*>(input.data())),
                  "aclnnGeluV2 aclSetInputTensorAddr");
      CheckStatus(aclSetOutputTensorAddr(executor_, 0, t_out, out.data()),
                  "aclnnGeluV2 aclSetOutputTensorAddr");
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_, "gelu");
    CheckStatus(aclnnGeluV2(arena.buf, ws_size_, executor_, stream),
                "aclnnGeluV2");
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

  int64_t approx_mode_{0};

  mutable ascend::AclTensorCache in_cache_;

  mutable ascend::AclTensorCache out_cache_;

  mutable aclOpExecutor* executor_{nullptr};

  mutable uint64_t ws_size_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_GELU_KERNEL_H_
