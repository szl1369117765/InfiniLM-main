#include "base/fused_add_rms_norm.h"
#include "base/topk_softmax.h"
#include "base/moe_fused_dense.h"
#include "base/flash_attn_varlen_func.h"
#include "base/flash_attn_with_kvcache.h"
#include "base/matmul.h"
#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace infinilm;

struct Session {
    explicit Session(int device)
        : runtime(runtime::Runtime::create({runtime::Device::Type::kHygon, device})) {
        runtime->activate();
    }

    template <class Operator, class... Args>
    void submit(const Args &...args) {
        execution::submit<Operator>(*runtime, execution::RecordingPolicy::DeviceOnly,
                                    infini::ops::Config::Automatic(), args...);
    }

    std::shared_ptr<runtime::Runtime> runtime;
};

PYBIND11_MODULE(_qwen235b_native, module) {
    using runtime::Tensor;
    py::class_<execution::graph::Graph, std::shared_ptr<execution::graph::Graph>>(module, "NativeGraph")
        .def("run", &execution::graph::Graph::run)
        .def("report", [](const execution::graph::Graph &graph) {
            const auto report = graph.execution_report();
            py::dict result;
            result["device_graph_segments"] = report.device_graph_segments;
            result["host_segments"] = report.host_segments;
            return result;
        });

    py::class_<Tensor>(module, "BorrowedTensor");
    module.def("borrow", [](std::uintptr_t ptr, runtime::Shape shape, runtime::Strides strides,
                            const std::string &dtype, int device) {
        using D = runtime::DataType;
        D type;
        if (dtype == "torch.bfloat16") type = D::kBFloat16;
        else if (dtype == "torch.float16") type = D::kFloat16;
        else if (dtype == "torch.float32") type = D::kFloat32;
        else if (dtype == "torch.int32") type = D::kInt32;
        else throw std::invalid_argument("Unsupported benchmark tensor type");
        return Tensor::strided_from_blob(reinterpret_cast<void *>(ptr), std::move(shape),
                                         std::move(strides), type, {runtime::Device::Type::kHygon, device});
    });

    py::class_<Session>(module, "Session")
        .def(py::init<int>())
        .def("begin_graph", [](Session &s) { s.runtime->startGraphRecording(true); })
        .def("end_graph", [](Session &s) { return s.runtime->stopGraphRecording(); })
        .def("cancel_graph", [](Session &s) { s.runtime->cancelGraphRecording(); })
        .def_property_readonly("stream", [](Session &s) {
            return reinterpret_cast<std::uintptr_t>(s.runtime->stream());
        })
        .def("residual_rms", [](Session &s, Tensor x, Tensor r, Tensor w) {
            s.submit<infini::ops::FusedAddRmsNorm>(x,r,std::optional<Tensor>{w},1.e-6f);
        })
        .def("route", [](Session &s, Tensor x, Tensor w, Tensor ids, Tensor sources, bool normalize) {
            const std::optional<Tensor> none;
            s.submit<infini::ops::TopkSoftmax>(x,none,none,normalize,w,ids,sources);
        })
        .def("moe", [](Session &s, Tensor y, Tensor x, Tensor w1, Tensor w2, Tensor p, Tensor ids, Tensor sorted, Tensor experts, Tensor total) {
            const std::optional<Tensor> none;
            s.submit<infini::ops::MoeFusedDense>(y,x,w1,w2,p,ids,sorted,experts,total,std::size_t{16},none,none);
        })
        .def("matmul", [](Session &s, Tensor a, Tensor b, Tensor out) {
            s.submit<infini::ops::Matmul>(a, b, out);
        })
        .def("flash", [](Session &s, Tensor q, Tensor k, Tensor v, Tensor lengths, Tensor table,
                         Tensor out, double scale) {
            const std::optional<Tensor> none;
            s.submit<infini::ops::FlashAttnWithKvcache>(
                q, k, v, none, none, none, none, std::optional<Tensor>{lengths}, none, none,
                std::optional<Tensor>{table}, none, std::optional<double>{scale},
                true, std::vector<std::int64_t>{-1, -1}, 0., true, std::int64_t{0}, false, out, none);
        })
        .def("prefill", [](Session &s, Tensor q, Tensor k, Tensor v, Tensor offsets,
                           Tensor table, std::int64_t max_q, std::int64_t max_k, Tensor out, double scale) {
            const std::optional<Tensor> none;
            s.submit<infini::ops::FlashAttnVarlenFunc>(
                q, k, v, offsets, offsets, none, k->ndim()==3 ? none : std::optional<Tensor>{table}, max_q, max_k,
                0.0, std::optional<double>{scale}, true, std::vector<std::int64_t>{-1, -1},
                0.0, false, false, out, none, none);
        });
}
