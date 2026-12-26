#ifndef INFINI_OPS_ASCEND_GELU_KERNEL_H_
#define INFINI_OPS_ASCEND_GELU_KERNEL_H_

#include <cstdint>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_gelu.h"
#include "base/gelu.h"
#include "native/ascend/aclnn_helpers_.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kAscend> : public Gelu {
 public:
  Operator(const Tensor input, const std::string approximate, Tensor out)
      : Gelu(input, approximate, out),
        in_cache_(input),
        out_cache_(out),
        out_acl_dtype_(ascend::ToAclDtype(out.dtype())) {
    shape_.reserve(out.ndim());
    for (size_t i = 0; i < out.ndim(); ++i) {
      shape_.push_back(static_cast<int64_t>(out.size(i)));
    }
    if (shape_.empty()) {
      shape_.push_back(1);
    }
  }

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    out_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_out = out_cache_.get(out.data());

    if (approximate == "none") {
      uint64_t ws_size = 0;
      aclOpExecutor* executor = nullptr;
      ascend::RequireAcl(
          aclnnGeluGetWorkspaceSize(t_in, t_out, &ws_size, &executor),
          "aclnnGeluGetWorkspaceSize");
      auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size);
      ascend::RequireAcl(aclnnGelu(arena.buf, ws_size, executor, stream),
                         "aclnnGelu");
      return;
    }

    // Exact PyTorch tanh GELU in FP32:
    //   0.5 * x * (1 + tanh(z)) = x * sigmoid(2 * z),
    //   where 2 * z = 2 * sqrt(2 / pi) * (x + 0.044715 * x^3).
    constexpr float kCubicCoeff = 0.044715F;
    constexpr float kTwoSqrt2OverPiMinusOne = 0.5957691216057308F;

    const size_t f32_bytes = static_cast<size_t>(out.numel()) * sizeof(float);
    ascend::BumpArena temp(stream, ascend::AlignUp(f32_bytes) * 3,
                           "ascend_gelu_tanh");
    auto t_x =
        ascend::MakeContigAclTensor(temp.Alloc(f32_bytes), shape_, ACL_FLOAT);
    auto t_tmp1 =
        ascend::MakeContigAclTensor(temp.Alloc(f32_bytes), shape_, ACL_FLOAT);
    auto t_tmp2 =
        ascend::MakeContigAclTensor(temp.Alloc(f32_bytes), shape_, ACL_FLOAT);

    if (input.dtype() == DataType::kFloat32 && input.IsContiguous()) {
      ascend::RunInplaceCopy(t_x.get(), t_in, stream);
    } else {
      ascend::RunCast(t_in, ACL_FLOAT, t_x.get(), stream);
    }

    // tmp1 = x^2, tmp2 = x^3
    ascend::RunMul(t_x.get(), t_x.get(), t_tmp1.get(), stream);
    ascend::RunMul(t_tmp1.get(), t_x.get(), t_tmp2.get(), stream);

    // tmp1 = x + 0.044715 * x^3
    RunScaledAdd(t_x.get(), t_tmp2.get(), kCubicCoeff, t_tmp1.get(), stream);

    // tmp2 = tmp1 + 0.5957691216057308 * tmp1 = 2 * sqrt(2 / pi) * tmp1
    RunScaledAdd(t_tmp1.get(), t_tmp1.get(), kTwoSqrt2OverPiMinusOne,
                 t_tmp2.get(), stream);

    // tmp1 = sigmoid(tmp2), tmp2 = x * tmp1
    ascend::RunSigmoid(t_tmp2.get(), t_tmp1.get(), stream);
    ascend::RunMul(t_x.get(), t_tmp1.get(), t_tmp2.get(), stream);

    if (out.dtype() == DataType::kFloat32) {
      ascend::RunInplaceCopy(t_out, t_tmp2.get(), stream);
    } else {
      ascend::RunCast(t_tmp2.get(), out_acl_dtype_, t_out, stream);
    }
  }

 private:
  static void RunScaledAdd(const aclTensor* a, const aclTensor* b, float alpha,
                           aclTensor* out, aclrtStream stream) {
    aclScalar* s_alpha = aclCreateScalar(&alpha, ACL_FLOAT);
    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    auto ret = aclnnAddGetWorkspaceSize(a, b, s_alpha, out, &ws, &ex);
    aclDestroyScalar(s_alpha);
    ascend::RequireAcl(ret, "aclnnAddGetWorkspaceSize(gelu_tanh)");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws);
    ascend::RequireAcl(aclnnAdd(arena.buf, ws, ex, stream),
                       "aclnnAdd(gelu_tanh)");
  }

  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache out_cache_;
  aclDataType out_acl_dtype_{ACL_BF16};
  std::vector<int64_t> shape_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_GELU_KERNEL_H_
