#ifndef INFINI_OPS_NINETOOTHED_ASCEND_SOFTMAX_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_SOFTMAX_H_

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "acl/acl.h"
#include "base/softmax.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Softmax, Device::Type::kAscend, 9> : public Softmax {
 public:
  using Softmax::Softmax;
  using Softmax::operator();

  static bool supports(const Tensor input, const int64_t dim,
                       const std::optional<DataType> dtype, const Tensor out) {
    if (input.ndim() < 2 || input.shape() != out.shape()) return false;
    const int64_t norm_dim =
        dim < 0 ? dim + static_cast<int64_t>(input.ndim()) : dim;
    if (norm_dim != static_cast<int64_t>(input.ndim()) - 1) return false;
    const auto dt = input.dtype();
    // Guard against regressions on very large multi-million-element Softmax
    // tensors where CANN's native SoftmaxV2 has higher sustained throughput.
    return (dt == DataType::kBFloat16 || dt == DataType::kFloat16) &&
           out.dtype() == dt && (!dtype.has_value() || *dtype == dt) &&
           input.IsContiguous() && out.IsContiguous() &&
           input.size(-1) <= 5120 && out.numel() > 0 && out.numel() <= 1048576;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const int64_t /*dim*/,
                  const std::optional<DataType> /*dtype*/,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t n = static_cast<int64_t>(out.size(-1));
    const int64_t m = static_cast<int64_t>(out.numel()) / n;
    const auto launch = (input.dtype() == DataType::kFloat16)
                            ? launch_nt_ascend_softmax_fp16
                            : launch_nt_ascend_softmax_bf16;
    const int rc = launch(reinterpret_cast<int64_t>(input.data()),
                          reinterpret_cast<int64_t>(out.data()), m, n, n, 1, m,
                          n, n, 1, stream);
    if (rc != 0) {
      throw std::runtime_error("NineToothed Ascend `Softmax` launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_SOFTMAX_H_
