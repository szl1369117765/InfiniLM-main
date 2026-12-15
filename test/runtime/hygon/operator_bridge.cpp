#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"
#include "execution/submit.hpp"
#include "base/deepseek_v4_route.h"
#include "base/deepseek_v4_sparse_mla.h"
#include "base/per_channel_quant_i8.h"
#include "base/i8_gemm.h"
#include "base/gemm.h"
#include "base/causal_conv1d.h"
#include "base/mamba_selective_scan.h"
#include "base/paged_attention_infinilm.h"
#include "base/paged_attention_prefill_infinilm.h"
namespace py=pybind11;
using namespace infinilm;
using runtime::Tensor;
struct Session {
 std::shared_ptr<runtime::Runtime> rt;
 Session(int device):rt(runtime::Runtime::create({runtime::Device::Type::kHygon,device})){rt->activate();}
 template<class Op,class... A>void call(const A&... a){
  execution::submit<Op>(*rt,execution::RecordingPolicy::DeviceOnly,Op::DefaultConfig(rt->device().type()),a...);
 }
};
PYBIND11_MODULE(_benchmark_native,m){
 py::class_<Tensor>(m,"BorrowedTensor",py::module_local());
 m.def("borrow",[](uintptr_t ptr,runtime::Shape shape,runtime::Strides strides,std::string dtype,int device){
  using D=runtime::DataType;
  D dt;
  if(dtype=="torch.float32")dt=D::kFloat32;
  else if(dtype=="torch.bfloat16")dt=D::kBFloat16;
  else if(dtype=="torch.float16")dt=D::kFloat16;
  else if(dtype=="torch.int64")dt=D::kInt64;
  else if(dtype=="torch.int32")dt=D::kInt32;
  else if(dtype=="torch.int8")dt=D::kInt8;
  else if(dtype=="torch.uint8")dt=D::kUInt8;
  else throw std::invalid_argument("unsupported borrowed dtype "+dtype);
  return Tensor::strided_from_blob(reinterpret_cast<void*>(ptr),shape,strides,dt,{runtime::Device::Type::kHygon,device});
 });
 py::class_<Session>(m,"Session")
 .def(py::init<int>())
 .def_property_readonly("stream",[](Session&s){return reinterpret_cast<uintptr_t>(s.rt->stream());})
 .def("route",[](Session&s,Tensor x,Tensor bias,Tensor w,Tensor ids,double scale){
  s.call<infini::ops::DeepseekV4Route>(x,std::optional<Tensor>{bias},std::optional<Tensor>{},std::optional<Tensor>{},scale,w,ids);
 })
 .def("mla",[](Session&s,Tensor q,Tensor cache,Tensor ids,Tensor lengths,Tensor sink,
              std::optional<Tensor> extra,std::optional<Tensor> extra_ids,std::optional<Tensor> extra_len,int64_t page,double scale,Tensor out){

  // Preserve global page ids and the entire cache. Tile only the query axis.
  const size_t rows=q->size(0), tile=2048;
  if(rows<=tile || q->size(1)!=64){s.call<infini::ops::DeepseekV4SparseMla>(q,cache,ids,lengths,sink,extra,extra_ids,extra_len,page,scale,out);return;}
  for(size_t start=0;start<rows;start+=tile){
    size_t len=std::min(tile,rows-start);
    auto cut=[&](Tensor t){return t->narrow({{0,start,len}});};
    auto opt=[&](std::optional<Tensor> t)->std::optional<Tensor>{
       if(t) return cut(*t);
       return std::nullopt;
    };
    s.call<infini::ops::DeepseekV4SparseMla>(cut(q),cache,cut(ids),cut(lengths),
        sink,extra,opt(extra_ids),opt(extra_len),page,scale,cut(out));
  }
 })
 .def("conv",[](Session&s,Tensor x,Tensor w,Tensor state,Tensor bias,Tensor indices,Tensor out){
  s.call<infini::ops::CausalConv1d>(x,w,state,std::optional<Tensor>{bias},std::optional<Tensor>{},std::optional<Tensor>{},std::optional<Tensor>{indices},out,std::optional<Tensor>{});
 })
 .def("scan",[](Session&s,Tensor out,Tensor x,Tensor dt,Tensor b,Tensor c,Tensor a,Tensor d,Tensor gate,Tensor bias,Tensor state){
  s.call<infini::ops::MambaSelectiveScan>(out,x,dt,b,c,a,d,gate,bias,state);
 })
 .def("quant",[](Session&s,Tensor x,Tensor q,Tensor scale){s.call<infini::ops::PerChannelQuantI8>(x,q,scale);})
 .def("gemm",[](Session&s,Tensor x,Tensor weight,Tensor out){s.call<infini::ops::Gemm>(x,weight->permute({1,0}),out);})
 .def("i8gemm",[](Session&s,Tensor x,Tensor xs,Tensor weight,Tensor ws,Tensor out){
  s.call<infini::ops::I8Gemm>(out,x,xs,weight->permute({1,0}),ws,std::optional<Tensor>{});
 });
}
