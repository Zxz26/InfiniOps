#ifndef INFINI_OPS_NINETOOTHED_ASCEND_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_RMS_NORM_H_

#include <cstdint>
#include <stdexcept>

#include "acl/acl.h"
#include "base/rms_norm.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kAscend, 9> : public RmsNorm {
 public:
  using RmsNorm::RmsNorm;

  using RmsNorm::operator();

  static bool supports(const Tensor input, const Tensor weight, float,
                       const Tensor out) {
    const auto dt = input.dtype();
    return Valid(input, weight, out) &&
           (dt == DataType::kBFloat16 || dt == DataType::kFloat16) &&
           input.IsContiguous() && weight.IsContiguous() &&
           out.IsContiguous() && input.size(-1) <= 7168 && out.numel() > 0;
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor out) {
    return supports(input, weight, 1e-6f, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t n = static_cast<int64_t>(out.size(-1));
    const int64_t m = static_cast<int64_t>(out.numel()) / n;
    const auto launch = (input.dtype() == DataType::kFloat16)
                            ? launch_nt_ascend_rms_norm_fp16
                            : launch_nt_ascend_rms_norm_bf16;
    const int rc = launch(reinterpret_cast<int64_t>(input.data()),
                          reinterpret_cast<int64_t>(weight.data()), eps,
                          reinterpret_cast<int64_t>(out.data()), m, n, n, 1, n,
                          1, m, n, n, 1, stream);
    if (rc != 0) {
      throw std::runtime_error("NineToothed Ascend `RmsNorm` launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_RMS_NORM_H_
