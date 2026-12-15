// DTK binding of a fixed-address TP row queue. Both torch source buffers
// and the communicator are borrowed and outlive the plan in worker07.py.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "layers/linear/linear.hpp"
#include "runtime/runtime.hpp"
#include "execution/graph/graph.hpp"
#include <infini/rt.h>
namespace py=pybind11;
using namespace infinilm::runtime;
using infinilm::nn::RowParallelLinear;
using namespace infinilm::execution::graph;
namespace rt=infini::rt::runtime;
using ptr=uintptr_t;

class Queue {
    std::shared_ptr<Runtime> runtime;
    std::vector<std::shared_ptr<RowParallelLinear>> rows;
    Tensor staging;
    std::vector<Tensor> slots,ys;
    std::vector<ptr> sources;
    std::shared_ptr<Graph> graph;
    bool live=false;
    void stage() {
        runtime->memcpyD2D(staging->data(),reinterpret_cast<void*>(sources.front()),staging->nbytes());
    }
    void run_rows() {
        ys.clear();
        for(size_t j=0;j<slots.size();++j)
            ys.push_back(rows[j]->forward(*runtime,slots[j]));
    }
public:
    Queue(int rank,size_t b,size_t l,ptr comm,ptr w,std::vector<ptr> inputs):sources(std::move(inputs)) {
        if(!comm || !w || sources.empty() || !b || l%2 || !l) throw std::invalid_argument("layout");
        infini::rt::set_runtime_device_type(Device::Type::kHygon);
        if(int(rt::SetDevice(rank))) throw std::runtime_error("device");
        runtime=Runtime::create(Device{Device::Type::kHygon,rank});
        auto& r=*runtime;
        r.enableOwnerDrainFailStop();
        r.activate();
        staging=Tensor::empty(r,{sources.size()*b,l/2},DataType::kFloat16);
        for(auto src:sources) {
            if(!src) throw std::invalid_argument("input");
            if(src!=sources.front()+slots.size()*b*l)
                throw std::invalid_argument("packed input required");
            slots.push_back(staging->narrow({{0,slots.size()*b,b}}));
            auto layer=std::make_shared<RowParallelLinear>(r,l,l,false,DataType::kFloat16,rank,2,reinterpret_cast<infinicclComm_t>(comm));
            auto weight=layer->weight();
            if(weight->nbytes()!=l*l) throw std::runtime_error("weight shard size");
            r.memcpyD2D(weight->data(),reinterpret_cast<void*>(w),weight->nbytes());
            layer->process_weights_after_loading(r,false);
            rows.push_back(layer);
        }
        stage();run_rows();r.syncStream();ys.clear();
        r.startGraphRecording(true);
        try {
            // Coalesce adjacent input shards into one in-graph D2D before
            // the K GEMMs and K reductions. No host-side input copy loop on replay.
            r.addGraphOperator(std::make_shared<RecordedCall>([this]{stage();},true));
            run_rows();
            graph=r.stopGraphRecording();
        } catch(...) {r.cancelGraphRecording();throw;}
        r.syncStream();
        auto h=graph->execution_report();
        if(!h.capture_attempted || h.host_segments || !h.fallback_reason.empty() ||
            h.device_graph_segments!=1 || h.operator_count!=2*rows.size()+1)
            throw std::runtime_error("incomplete device capture "+std::to_string(h.operator_count)+":"+std::to_string(h.device_graph_segments));
    }
    ~Queue() { if(runtime) {runtime->activate();runtime->syncStream();} }
    ptr stream() const {return reinterpret_cast<ptr>(runtime->stream());}
    void submit() {
        if(live) throw std::runtime_error("complete before resubmission");
        runtime->activate();
        graph->run();
        live=true;
    }
    void complete() {
        if(!live) throw std::runtime_error("empty");
        runtime->syncStream();
        live=false;
    }
    void fallback(ptr dst) {
        if(live) throw std::runtime_error("busy");
        runtime->activate();
        auto saved=ys;
        stage();run_rows();runtime->syncStream();
        read(dst);ys=std::move(saved);
    }
    void read(ptr dst) {
        if(live || !dst) throw std::runtime_error("not ready");
        for(auto &y:ys) {
            runtime->memcpyD2H(reinterpret_cast<void*>(dst),y->data(),y->nbytes());
            dst+=y->nbytes();
        }
    }
    std::vector<size_t> report() const {
        auto h=graph->execution_report();
        return {h.operator_count,h.device_graph_segments,h.host_segments};
    }
};
PYBIND11_MODULE(submit_native,m) {
    py::class_<Queue>(m,"Queue")
        .def(py::init<int,size_t,size_t,ptr,ptr,std::vector<ptr>>())
        .def("stream",&Queue::stream).def("read",&Queue::read)
        .def("submit",&Queue::submit).def("complete",&Queue::complete)
        .def("fallback",&Queue::fallback).def("report",&Queue::report);
}
