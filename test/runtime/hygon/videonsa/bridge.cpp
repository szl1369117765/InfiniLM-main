#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace rt = infinilm::runtime;
namespace ex = infinilm::execution;
using Graph = ex::graph::Graph;

namespace {
struct State {
    std::shared_ptr<rt::Runtime> runtime;
    std::vector<rt::Tensor> args;
    bool is_prefill;
    int top, block, window;
    float scale;
    std::shared_ptr<Graph> graph;

    void submit() const {
        auto &r = *runtime;
        auto device = r.device().type();
        if (is_prefill) {
            using Op = infini::ops::NsaVideonsaPrefill;
            ex::submit<Op>(r, ex::RecordingPolicy::DeviceOnly, Op::DefaultConfig(device),
                           args[0], args[1], args[2], args[3], args[4], args[5], top, block, window, args[6]);
        } else {
            using Op = infini::ops::NsaVideonsaSelector;
            ex::submit<Op>(r, ex::RecordingPolicy::DeviceOnly, Op::DefaultConfig(device),
                           args[0], args[1], args[2], top, block, scale, args[3]);
        }
    }
};

template<class F> int guard(F &&fn, char *message, size_t cap) noexcept {
    try { fn(); return 0; }
    catch (const std::exception &e) { std::snprintf(message, cap, "%s", e.what()); return 1; }
    catch (...) { std::snprintf(message, cap, "unknown native Graph error"); return 2; }
}
}

extern "C" int lm_make(void **result, void **p, const int64_t *d,
                       int is_prefill, int bf16, int gate32, int top, int block, int window,
                       float scale, int device, void *parent, char *err, size_t cap) noexcept {
    return guard([&] {
        auto s = std::make_unique<State>();
        if (d[0]<=0 || d[1]<=0 || d[2]<=0 || d[3]<=0 || block<=0 || top<=0)
            throw std::invalid_argument("nonpositive graph dimensions");
        const auto b=size_t(d[0]), t=size_t(d[1]), hq=size_t(d[2]), hk=size_t(d[3]);
        const rt::Device dev{rt::Device::Type::kHygon, device};
        s->runtime=parent ? static_cast<State*>(parent)->runtime : rt::Runtime::create(dev);
        s->runtime->activate();
        auto dtype=bf16?rt::DataType::kBFloat16:rt::DataType::kFloat16;
        auto gate=gate32?rt::DataType::kFloat32:dtype;
        auto view=[&](size_t i,rt::Shape shape,rt::DataType dt) {
            if (!p[i]) throw std::invalid_argument("null graph tensor");
            return rt::Tensor::from_blob(p[i],shape,dt,dev);
        };
        s->is_prefill=is_prefill; s->top=top; s->block=block; s->window=window; s->scale=scale;
        if (is_prefill) {
            s->args={view(0,{b,t,hq,128},dtype),view(1,{b,t,hk,128},dtype),view(2,{b,t,hk,128},dtype),
                     view(3,{b,t,hq},gate),view(4,{b,t,hq},gate),view(5,{b,t,hq},gate),
                     view(6,{b,t,hq,128},gate)};
        } else {
            s->args={view(0,{b,t,hq,128},dtype),view(1,{b,(t+block-1)/block,hk,128},dtype),
                     view(2,{b,hq,t},rt::DataType::kFloat32),
                     view(3,{b,t,hk,size_t(top)},rt::DataType::kInt32)};
        }
        *result=s.release();
    },err,cap);
}

extern "C" void *lm_stream(void *p) noexcept { return static_cast<State*>(p)->runtime->stream(); }
extern "C" int lm_run(void *p,int replay,char *err,size_t cap) noexcept {
    return guard([&] {
        auto &s=*static_cast<State*>(p);
        if (replay) {
            if (!s.graph) throw std::logic_error("no native Graph was captured");
            s.graph->run();
        } else {
            s.submit();
        }
    },err,cap);
}
extern "C" int lm_capture(void *p,size_t *counts,char *err,size_t cap) noexcept {
    return guard([&] {
        auto &s=*static_cast<State*>(p);
        if(s.graph) throw std::logic_error("Graph capture can run only once");
        s.runtime->syncStream();
        s.runtime->startGraphRecording(true);
        try { s.submit(); s.graph=s.runtime->stopGraphRecording(); }
        catch (...) { s.runtime->cancelGraphRecording(); throw; }
        const auto g=s.graph->execution_report();
        if(!g.capture_attempted || g.device_graph_segments!=1 || g.host_segments || g.operator_count!=1
           || !g.fallback_reason.empty())
            throw std::runtime_error("expected one native device Graph segment and no fallback");
        counts[0]=g.device_graph_segments; counts[1]=g.host_segments; counts[2]=g.operator_count;
    },err,cap);
}
extern "C" int lm_close(void *p,char *err,size_t cap) noexcept {
    return guard([&] {
        auto *s=static_cast<State*>(p);
        s->runtime->syncStream();
        delete s;
    },err,cap);
}
