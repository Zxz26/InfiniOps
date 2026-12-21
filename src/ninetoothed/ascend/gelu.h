#ifndef INFINI_OPS_NINETOOTHED_ASCEND_GELU_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_GELU_H_

#include <cstdint>
#include <stdexcept>
#include <string>

#include "acl/acl.h"
#include "base/gelu.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kAscend, 9> : public Gelu {
 public:
  using Gelu::Gelu;
  using Gelu::operator();

  static bool supports(const Tensor input, const std::string approximate,
                       const Tensor out) {
    // Dispatch slot-9 for approximate=="none" (1.46x faster than ACLNN GeluV2);
    // approximate=="tanh" falls back cleanly to ACLNN's hardware tanh
    // polynomial.
    const auto dt = input.dtype();
    return (dt == DataType::kBFloat16 || dt == DataType::kFloat16) &&
           out.dtype() == dt && input.shape() == out.shape() &&
           input.IsContiguous() && out.IsContiguous() &&
           approximate == "none" && out.numel() > 0;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::string /*approximate*/,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t n = static_cast<int64_t>(out.numel());
    const auto launch = (input.dtype() == DataType::kFloat16)
                            ? launch_nt_ascend_gelu_none_fp16
                            : launch_nt_ascend_gelu_none_bf16;
    const int rc =
        launch(reinterpret_cast<int64_t>(input.data()),
               reinterpret_cast<int64_t>(out.data()), n, 1, n, 1, stream);
    if (rc != 0) {
      throw std::runtime_error("NineToothed Ascend `Gelu` launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_GELU_H_
