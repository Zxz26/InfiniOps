#ifndef INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_convolution.h"
#include "base/convolution.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kAscend> : public Convolution {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       std::optional<Tensor> bias,
                       const std::vector<int64_t> stride,
                       const std::vector<int64_t> padding,
                       const std::vector<int64_t> dilation,
                       const bool transposed,
                       const std::vector<int64_t> output_padding,
                       const int64_t groups, const Tensor out) {
    if (transposed || groups <= 0) return false;
    if (input.ndim() < 3 || input.ndim() > 5) return false;
    if (weight.ndim() != input.ndim() || out.ndim() != input.ndim()) {
      return false;
    }
    const auto spatial = input.ndim() - 2;
    if (stride.size() != spatial || padding.size() != spatial ||
        dilation.size() != spatial || output_padding.size() != spatial) {
      return false;
    }
    if (!std::all_of(output_padding.begin(), output_padding.end(),
                     [](int64_t v) { return v == 0; })) {
      return false;
    }
    if (input.device() != weight.device() || input.device() != out.device()) {
      return false;
    }
    if (!IsSupportedDtype(input.dtype()) || input.dtype() != weight.dtype() ||
        input.dtype() != out.dtype()) {
      return false;
    }
    if (out.HasBroadcastDim()) return false;
    if (bias.has_value()) {
      if (bias->device() != input.device() || bias->ndim() != 1 ||
          bias->size(0) != weight.size(0) ||
          !IsSupportedDtype(bias->dtype())) {
        return false;
      }
    }
    return true;
  }

  Operator(const Tensor input, const Tensor weight, std::optional<Tensor> bias,
           const std::vector<int64_t> stride,
           const std::vector<int64_t> padding,
           const std::vector<int64_t> dilation, const bool transposed,
           const std::vector<int64_t> output_padding, const int64_t groups,
           Tensor out)
      : Convolution(input, weight, bias, stride, padding, dilation, transposed,
                    output_padding, groups, out),
        transposed_(transposed),
        output_padding_(output_padding),
        in_cache_(input, ConvFormat(input.ndim())),
        weight_cache_(weight, ConvFormat(weight.ndim())),
        out_cache_(out, ConvFormat(out.ndim())) {
    if (bias.has_value()) {
      bias_cache_ = FormattedTensorCache(*bias, ACL_FORMAT_ND);
    }
    stride_arr_ = aclCreateIntArray(metadata_.stride.data(),
                                    metadata_.stride.size());
    padding_arr_ = aclCreateIntArray(metadata_.padding.data(),
                                     metadata_.padding.size());
    dilation_arr_ = aclCreateIntArray(metadata_.dilation.data(),
                                      metadata_.dilation.size());
    output_padding_arr_ = aclCreateIntArray(output_padding_.data(),
                                            output_padding_.size());
    if (!stride_arr_ || !padding_arr_ || !dilation_arr_ ||
        !output_padding_arr_) {
      throw std::runtime_error("Convolution: aclCreateIntArray failed");
    }
  }

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;

    if (stride_arr_) aclDestroyIntArray(stride_arr_);
    if (padding_arr_) aclDestroyIntArray(padding_arr_);
    if (dilation_arr_) aclDestroyIntArray(dilation_arr_);
    if (output_padding_arr_) aclDestroyIntArray(output_padding_arr_);
  }

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias,
                  const std::vector<int64_t> /*stride*/,
                  const std::vector<int64_t> /*padding*/,
                  const std::vector<int64_t> /*dilation*/,
                  const bool /*transposed*/,
                  const std::vector<int64_t> /*output_padding*/,
                  const int64_t /*groups*/, Tensor out) const override {
    if (metadata_.output_size == 0) return;

    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_weight = weight_cache_.get(const_cast<void*>(weight.data()));
    aclTensor* t_bias =
        metadata_.has_bias ? bias_cache_.get(const_cast<void*>(bias->data()))
                           : nullptr;
    auto t_out = out_cache_.get(out.data());

    aclOpExecutor* executor = nullptr;
    uint64_t ws_size = 0;
    constexpr int8_t kCubeMathType = 0;
    CheckStatus(aclnnConvolutionGetWorkspaceSize(
                    t_in, t_weight, t_bias, stride_arr_, padding_arr_,
                    dilation_arr_, transposed_, output_padding_arr_,
                    metadata_.groups, t_out, kCubeMathType, &ws_size,
                    &executor),
                "aclnnConvolutionGetWorkspaceSize");

    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, ws_size, "convolution");
    CheckStatus(aclnnConvolution(arena.buf, ws_size, executor, stream),
                "aclnnConvolution");
  }

 private:
  class FormattedTensorCache {
   public:
    FormattedTensorCache() = default;

    FormattedTensorCache(const Tensor& t, aclFormat format)
        : dtype_(ascend::ToAclDtype(t.dtype())), format_(format) {
      shape_.assign(t.shape().begin(), t.shape().end());
      strides_.assign(t.strides().begin(), t.strides().end());
      int64_t storage_elems = 1;
      for (size_t i = 0; i < shape_.size(); ++i) {
        if (shape_[i] == 0) {
          storage_elems = 0;
          break;
        }
        if (strides_[i] > 0 && shape_[i] > 1) {
          storage_elems += static_cast<int64_t>(shape_[i] - 1) * strides_[i];
        }
      }
      storage_shape_ = {storage_elems};
    }

    ~FormattedTensorCache() {
      if (tensor_ && ascend::IsAclRuntimeAlive()) {
        aclDestroyTensor(tensor_);
      }
    }

    FormattedTensorCache(const FormattedTensorCache&) = delete;
    FormattedTensorCache& operator=(const FormattedTensorCache&) = delete;

    FormattedTensorCache(FormattedTensorCache&& o) noexcept
        : shape_(std::move(o.shape_)),
          strides_(std::move(o.strides_)),
          storage_shape_(std::move(o.storage_shape_)),
          dtype_(o.dtype_),
          format_(o.format_),
          tensor_(o.tensor_) {
      o.tensor_ = nullptr;
    }

    FormattedTensorCache& operator=(FormattedTensorCache&& o) noexcept {
      if (this != &o) {
        if (tensor_ && ascend::IsAclRuntimeAlive()) {
          aclDestroyTensor(tensor_);
        }
        shape_ = std::move(o.shape_);
        strides_ = std::move(o.strides_);
        storage_shape_ = std::move(o.storage_shape_);
        dtype_ = o.dtype_;
        format_ = o.format_;
        tensor_ = o.tensor_;
        o.tensor_ = nullptr;
      }
      return *this;
    }

    aclTensor* get(void* data) const {
      if (tensor_) {
        aclSetRawTensorAddr(tensor_, data);
        return tensor_;
      }
      tensor_ = aclCreateTensor(
          shape_.data(), static_cast<int64_t>(shape_.size()), dtype_,
          strides_.data(), /*storageOffset=*/0, format_, storage_shape_.data(),
          static_cast<int64_t>(storage_shape_.size()), data);
      if (!tensor_) {
        throw std::runtime_error("Convolution: aclCreateTensor failed");
      }
      return tensor_;
    }

   private:
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    std::vector<int64_t> storage_shape_;
    aclDataType dtype_{ACL_DT_UNDEFINED};
    aclFormat format_{ACL_FORMAT_ND};
    mutable aclTensor* tensor_{nullptr};
  };

  static bool IsSupportedDtype(DataType dtype) {
    return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
           dtype == DataType::kFloat32;
  }

  static aclFormat ConvFormat(size_t ndim) {
    switch (ndim) {
      case 3:
        return ACL_FORMAT_NCL;
      case 4:
        return ACL_FORMAT_NCHW;
      case 5:
        return ACL_FORMAT_NCDHW;
      default:
        return ACL_FORMAT_ND;
    }
  }

  static void CheckStatus(int64_t status, const char* op) {
    if (status != ACL_SUCCESS) {
      throw std::runtime_error(std::string(op) + " failed with ACL status " +
                               std::to_string(status));
    }
  }

  bool transposed_{false};
  std::vector<int64_t> output_padding_;
  mutable FormattedTensorCache in_cache_;
  mutable FormattedTensorCache weight_cache_;
  mutable FormattedTensorCache bias_cache_;
  mutable FormattedTensorCache out_cache_;
  aclIntArray* stride_arr_{nullptr};
  aclIntArray* padding_arr_{nullptr};
  aclIntArray* dilation_arr_{nullptr};
  aclIntArray* output_padding_arr_{nullptr};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_
