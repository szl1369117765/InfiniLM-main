#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "base/causal_conv1d.h"
#include "base/mamba_selective_scan.h"
#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"

namespace py = pybind11;
using namespace infinilm;
using runtime::Tensor;

struct NativeGraphSession {
  std::shared_ptr<runtime::Runtime> rt;
  explicit NativeGraphSession(int device)
      : rt(runtime::Runtime::create({runtime::Device::Type::kHygon, device})) {
    rt->activate();
  }
  template <class Op, class... Args>
  void call(const Args &...args) {
    execution::submit<Op>(*rt, execution::RecordingPolicy::DeviceOnly,
                          Op::DefaultConfig(rt->device().type()), args...);
  }
};

PYBIND11_MODULE(_indicator5_native_graph, m) {
  py::class_<Tensor>(m, "BorrowedTensor", py::module_local());
  m.def("borrow", [](uintptr_t ptr, runtime::Shape shape,
                     runtime::Strides strides, const std::string &dtype,
                     int device) {
    using D = runtime::DataType;
    D dt;
    if (dtype == "torch.float32") dt = D::kFloat32;
    else if (dtype == "torch.bfloat16") dt = D::kBFloat16;
    else if (dtype == "torch.float16") dt = D::kFloat16;
    else if (dtype == "torch.int64") dt = D::kInt64;
    else if (dtype == "torch.int32") dt = D::kInt32;
    else if (dtype == "torch.int8") dt = D::kInt8;
    else if (dtype == "torch.uint8") dt = D::kUInt8;
    else throw std::invalid_argument("Unsupported borrowed dtype " + dtype);
    return Tensor::strided_from_blob(
        reinterpret_cast<void *>(ptr), shape, strides, dt,
        {runtime::Device::Type::kHygon, device});
  });
  using Graph = execution::graph::Graph;
  py::class_<Graph, std::shared_ptr<Graph>>(
      m, "NativeGraph", py::module_local(), py::dynamic_attr())
      .def("run", &Graph::run)
      .def_property_readonly("report", [](const Graph &graph) {
        const auto report = graph.execution_report();
        py::dict result;
        result["operator_count"] = report.operator_count;
        result["device_graph_segments"] = report.device_graph_segments;
        result["host_segments"] = report.host_segments;
        result["capture_attempted"] = report.capture_attempted;
        result["fallback_reason"] = report.fallback_reason;
        return result;
      });
  py::class_<NativeGraphSession>(m, "Session")
      .def(py::init<int>())
      .def_property_readonly("stream", [](NativeGraphSession &session) {
        return reinterpret_cast<uintptr_t>(session.rt->stream());
      })
      .def("begin_graph", [](NativeGraphSession &session) {
        session.rt->startGraphRecording(true);
      })
      .def("end_graph", [](NativeGraphSession &session) {
        return session.rt->stopGraphRecording();
      }, py::keep_alive<0, 1>())
      .def("cancel_graph", [](NativeGraphSession &session) {
        session.rt->cancelGraphRecording();
      })
      .def("conv", [](NativeGraphSession &session, Tensor x, Tensor weight,
                       Tensor state, Tensor bias, Tensor indices, Tensor out) {
        session.call<infini::ops::CausalConv1d>(
            x, weight, state, std::optional<Tensor>{bias},
            std::optional<Tensor>{}, std::optional<Tensor>{},
            std::optional<Tensor>{indices}, out, std::optional<Tensor>{});
      })
      .def("scan", [](NativeGraphSession &session, Tensor out, Tensor x,
                       Tensor dt, Tensor b, Tensor c, Tensor a, Tensor d,
                       Tensor gate, Tensor bias, Tensor state) {
        session.call<infini::ops::MambaSelectiveScan>(out, x, dt, b, c, a, d,
                                                    gate, bias, state);
      });
}
