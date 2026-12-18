#include <cuda_runtime.h>
#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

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
  const Device device(Device::Type::kHygon, 0);
  return Tensor(reinterpret_cast<void*>(data_ptr), shape, dtype, device, strides);
}

py::object bind_op(const std::string& op, const std::vector<py::object>& objs,
                   int slot, bool inspect, const std::string& mode,
                   bool has_bias, int64_t kv_bound, double eps,
                   bool has_key, bool causal,
                   const std::vector<int64_t>& stride,
                   const std::vector<int64_t>& padding) {
  std::vector<Tensor> tensors;
  tensors.reserve(objs.size());
  for (const auto& obj : objs) {
    tensors.push_back(wrap_tensor(obj));
  }

  Handle handle;
  cudaStream_t current_stream = nullptr;
  handle.set_stream(current_stream);

  return py::cpp_function([=]() -> std::string {
    (void)objs;
    auto invoke = [&](auto* tag, const Config& resolved,
                      const auto&... args) -> std::string {
      using OpType = std::remove_pointer_t<decltype(tag)>;
      if (inspect) {
        return typeid(*OpType::Make(resolved, args...)).name();
      }
      OpType::Call(handle, resolved, args...);
      return {};
    };

    auto make_config = [&](auto* tag) -> Config {
      using OpType = std::remove_pointer_t<decltype(tag)>;
      if (slot >= 0) {
        Config cfg;
        cfg.set_implementation_index(static_cast<std::size_t>(slot));
        return cfg;
      }
      return OpType::DefaultConfig(Device::Type::kHygon);
    };

    const std::optional<Tensor> none;
    if (op == "conv") {
      const std::vector<int64_t> kernel{
          static_cast<int64_t>(tensors[1].size(2)),
          static_cast<int64_t>(tensors[1].size(3))};
      const std::vector<int64_t> zero{0, 0};
      const std::vector<int64_t> one{1, 1};
      return invoke(static_cast<Convolution*>(nullptr),
                    make_config(static_cast<Convolution*>(nullptr)), tensors[0],
                    tensors[1],
                    has_bias ? std::optional<Tensor>{tensors[2]} : none,
                    stride.empty() ? kernel : stride, padding, one, false,
                    zero, int64_t{1}, tensors.back());
    }
    if (op == "add") {
      return invoke(static_cast<Add*>(nullptr),
                    make_config(static_cast<Add*>(nullptr)), tensors[0],
                    tensors[1], 1.0, tensors[2]);
    }
    if (op == "silu_and_mul") {
      return invoke(static_cast<SiluAndMul*>(nullptr),
                    make_config(static_cast<SiluAndMul*>(nullptr)), tensors[0],
                    tensors[1]);
    }
    if (op == "gelu") {
      return invoke(static_cast<Gelu*>(nullptr),
                    make_config(static_cast<Gelu*>(nullptr)), tensors[0], mode,
                    tensors[1]);
    }
    if (op == "fused_add_rms_norm") {
      return invoke(static_cast<FusedAddRmsNorm*>(nullptr),
                    make_config(static_cast<FusedAddRmsNorm*>(nullptr)),
                    tensors[0], tensors[1],
                    std::optional<Tensor>{tensors[2]}, static_cast<float>(eps));
    }
    if (op == "rope") {
      const std::optional<Tensor> key_opt =
          has_key ? std::optional<Tensor>{tensors[2]} : none;
      const Tensor& cos_sin = has_key ? tensors[3] : tensors[2];
      return invoke(static_cast<RotaryEmbedding*>(nullptr),
                    make_config(static_cast<RotaryEmbedding*>(nullptr)),
                    tensors[0], tensors[1], key_opt, cos_sin, int64_t{128},
                    true, int64_t{0}, false);
    }
    if (op == "paged_decode") {
      FlashAttnWithKvcacheConfig cfg(kv_bound);
      if (slot >= 0) {
        cfg.set_implementation_index(static_cast<std::size_t>(slot));
      } else {
        cfg.set_implementation_index(Config::kAutomaticImplementation);
      }
      return invoke(static_cast<FlashAttnWithKvcache*>(nullptr), cfg,
                    tensors[0], tensors[1], tensors[2], none, none, none, none,
                    std::optional<Tensor>{tensors[3]}, none, none,
                    std::optional<Tensor>{tensors[4]}, none,
                    std::optional<double>{}, causal,
                    std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false,
                    tensors[5], none);
    }
    if (op == "dense_vision_fa") {
      FlashAttnWithKvcacheConfig cfg(0);
      if (slot >= 0) {
        cfg.set_implementation_index(static_cast<std::size_t>(slot));
      } else {
        cfg.set_implementation_index(Config::kAutomaticImplementation);
      }
      return invoke(static_cast<FlashAttnWithKvcache*>(nullptr), cfg,
                    tensors[0], tensors[1], tensors[2], none, none, none, none,
                    none, none, none, none, none, std::optional<double>{},
                    false, std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0},
                    false, tensors[3], none);
    }
    throw std::invalid_argument("unknown operator: " + op);
  });
}

}  // namespace

PYBIND11_MODULE(hygon_ops_harness, m) {
  m.def("bind", &bind_op, py::arg("op"), py::arg("tensors"),
        py::arg("slot") = -1, py::arg("inspect") = false,
        py::arg("mode") = "none", py::arg("has_bias") = false,
        py::arg("kv_bound") = 0, py::arg("eps") = 1e-6,
        py::arg("has_key") = true, py::arg("causal") = true,
        py::arg("stride") = std::vector<int64_t>{},
        py::arg("padding") = std::vector<int64_t>{0, 0});
}
