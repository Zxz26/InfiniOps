#include <musa_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

#include "base/add.h"
#include "base/convolution.h"
#include "base/flash_attn_varlen_func.h"
#include "base/flash_attn_with_kvcache.h"
#include "base/gelu.h"
#include "base/gemm.h"
#include "base/rotary_embedding.h"
#include "base/silu_and_mul.h"
#include "base/softmax.h"
#include "infini/ops.h"
#include "operator.h"

namespace py = pybind11;
using namespace infini::ops;

namespace {

DataType parse_dtype(const std::string& name) {
  if (name == "torch.bfloat16") return DataType::kBFloat16;
  if (name == "torch.float16") return DataType::kFloat16;
  if (name == "torch.float32") return DataType::kFloat32;
  if (name == "torch.int32") return DataType::kInt32;
  if (name == "torch.int64") return DataType::kInt64;
  throw std::invalid_argument("unsupported dtype: " + name);
}

Tensor wrap_tensor(py::object obj) {
  const auto data_ptr = obj.attr("data_ptr")().cast<uintptr_t>();
  const auto shape = obj.attr("shape").cast<std::vector<std::size_t>>();
  const auto strides = obj.attr("stride")().cast<std::vector<std::ptrdiff_t>>();
  const auto dtype = parse_dtype(py::str(obj.attr("dtype")).cast<std::string>());
  const Device device(Device::Type::kMoore, 0);
  return Tensor(reinterpret_cast<void*>(data_ptr), shape, dtype, device, strides);
}

py::object bind_op(const std::string& op, const std::vector<py::object>& objs,
                   int slot, bool inspect, const std::string& mode, bool has_bias) {
  std::vector<Tensor> tensors;
  tensors.reserve(objs.size());
  for (const auto& obj : objs) {
    tensors.push_back(wrap_tensor(obj));
  }

  const Handle handle;
  Config base_config;
  if (slot >= 0) {
    base_config.set_implementation_index(static_cast<std::size_t>(slot));
  }

  return py::cpp_function([=]() -> std::string {
    (void)objs;
    auto invoke = [&](auto* tag, const auto&... args) -> std::string {
      using OpType = std::remove_pointer_t<decltype(tag)>;
      Config resolved =
          slot >= 0 ? base_config : OpType::DefaultConfig(Device::Type::kMoore);
      FlashAttnWithKvcacheConfig attn_config(
          op == "decode" ? std::stoull(mode) : 0ULL);
      attn_config.set_implementation_index(resolved.implementation_index());
      const Config& cfg =
          op == "decode" ? static_cast<const Config&>(attn_config) : resolved;
      if (inspect) {
        return typeid(*OpType::Make(cfg, args...)).name();
      }
      OpType::Call(handle, cfg, args...);
      return {};
    };

    const std::optional<Tensor> none;
    if (op == "vision") {
      return invoke(static_cast<FlashAttnWithKvcache*>(nullptr), tensors[0],
                    tensors[1], tensors[2], none, none, none, none, none, none,
                    none, none, none, std::optional<double>{1.0 / std::sqrt(72.0)},
                    false, std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0},
                    false, tensors[3], none);
    }
    if (op == "decode") {
      return invoke(static_cast<FlashAttnWithKvcache*>(nullptr), tensors[0],
                    tensors[1], tensors[2], none, none, none, none,
                    std::optional<Tensor>{tensors[3]}, none, none,
                    std::optional<Tensor>{tensors[4]}, none,
                    std::optional<double>{1.0 / std::sqrt(128.0)}, true,
                    std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false,
                    tensors[5], none);
    }
    if (op == "prefill") {
      return invoke(static_cast<FlashAttnVarlenFunc*>(nullptr), tensors[0],
                    tensors[1], tensors[2], tensors[3], tensors[4], none,
                    std::optional<Tensor>{tensors[5]},
                    static_cast<int64_t>(tensors[0].size(0)),
                    static_cast<int64_t>(tensors[5].size(1) * 256), 0.0,
                    std::optional<double>{1.0 / std::sqrt(128.0)}, true,
                    std::vector<int64_t>{-1, -1}, 0.0, false, false, tensors[6],
                    none, none);
    }
    if (op == "conv") {
      const std::vector<int64_t> step{static_cast<int64_t>(tensors[1].size(2)),
                                      static_cast<int64_t>(tensors[1].size(3))};
      const std::vector<int64_t> zero{0, 0};
      const std::vector<int64_t> one{1, 1};
      return invoke(static_cast<Convolution*>(nullptr), tensors[0], tensors[1],
                    has_bias ? std::optional<Tensor>{tensors[2]} : none, step,
                    zero, one, false, zero, int64_t{1}, tensors.back());
    }
    if (op == "add") {
      return invoke(static_cast<Add*>(nullptr), tensors[0], tensors[1], 1.0,
                    tensors[2]);
    }
    if (op == "silu") {
      return invoke(static_cast<SiluAndMul*>(nullptr), tensors[0], tensors[1]);
    }
    if (op == "gelu") {
      return invoke(static_cast<Gelu*>(nullptr), tensors[0], mode, tensors[1]);
    }
    if (op == "rope") {
      const std::optional<Tensor> key =
          tensors.size() == 4 ? std::optional<Tensor>{tensors[2]} : none;
      const Tensor& cache = tensors.back();
      return invoke(static_cast<RotaryEmbedding*>(nullptr), tensors[0],
                    tensors[1], key, cache, int64_t{128}, true, int64_t{0},
                    false);
    }
    if (op == "gemm") {
      return invoke(static_cast<Gemm*>(nullptr), tensors[0], tensors[1], none,
                    std::optional<float>{
                        mode == "scaled" ? float(1.0 / std::sqrt(72.0)) : 1.0f},
                    std::optional<float>{0.0f}, std::optional<int>{},
                    std::optional<int>{}, tensors[2]);
    }
    if (op == "softmax") {
      return invoke(static_cast<Softmax*>(nullptr), tensors[0], int64_t{-1},
                    std::optional<DataType>{}, tensors[0]);
    }
    throw std::invalid_argument("unknown operator: " + op);
  });
}

}  // namespace

PYBIND11_MODULE(moore_ops_harness, m) {
  m.def("bind", &bind_op, py::arg("op"), py::arg("tensors"),
        py::arg("slot") = -1, py::arg("inspect") = false,
        py::arg("mode") = "none", py::arg("has_bias") = false);
}
