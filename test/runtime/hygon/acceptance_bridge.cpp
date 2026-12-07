#include "base/dynamic_quant_linear_i8.h"
#include "base/per_tensor_dequant_i8.h"
#include "base/flash_attn_with_kvcache.h"
#include "base/matmul.h"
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
template<class Op,class=void>struct HasSdkFactory:std::false_type{};
template<class Op>struct HasSdkFactory<Op,std::void_t<decltype(sizeof(infini::ops::detail::OperatorFactory<Op>))>>:std::true_type{};
#include "layer-dlpack.hpp"
struct Session {
 std::shared_ptr<runtime::Runtime> rt;
 std::unique_ptr<quantization::CompressedTensors> quant_layer;
 Session(int device):rt(runtime::Runtime::create({runtime::Device::Type::kHygon,device})){rt->activate();}
 template<class Op,class... A>void call(const A&... a){
  if constexpr(HasSdkFactory<Op>::value){
  execution::submit<Op>(*rt,execution::RecordingPolicy::DeviceOnly,Op::DefaultConfig(rt->device().type()),a...);
  }else{throw std::runtime_error("This installed SDK has no call binding for the requested operator");}
 }
};
PYBIND11_MODULE(_acceptance8910,m){
 py::class_<execution::graph::Graph,std::shared_ptr<execution::graph::Graph>>(m,"NativeGraph",py::module_local())
 .def("run",&execution::graph::Graph::run)
 .def("report",[](execution::graph::Graph&g){auto r=g.execution_report();py::dict d;d["operator_count"]=r.operator_count;d["device_graph_segments"]=r.device_graph_segments;d["host_segments"]=r.host_segments;d["fallback_reason"]=r.fallback_reason;return d;});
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
 .def("begin_graph",[](Session&s,bool required){s.rt->startGraphRecording(required);},py::arg("required")=true)
 .def("end_graph",[](Session&s){return s.rt->stopGraphRecording();})
 .def("cancel_graph",[](Session&s){s.rt->cancelGraphRecording();})
 .def_property_readonly("stream",[](Session&s){return reinterpret_cast<uintptr_t>(s.rt->stream());})
 .def("route",[](Session&s,Tensor x,Tensor bias,Tensor w,Tensor ids,double scale){
  s.call<infini::ops::DeepseekV4Route>(x,std::optional<Tensor>{bias},std::optional<Tensor>{},std::optional<Tensor>{},scale,w,ids);
 })
 .def("mla",[](Session&s,Tensor q,Tensor cache,Tensor ids,Tensor lengths,Tensor sink,
              std::optional<Tensor> extra,std::optional<Tensor> extra_ids,std::optional<Tensor> extra_len,int64_t page,double scale,Tensor out){
  s.call<infini::ops::DeepseekV4SparseMla>(q,cache,ids,lengths,sink,extra,extra_ids,extra_len,page,scale,out);
 })
 .def("conv",[](Session&s,Tensor x,Tensor w,Tensor state,Tensor bias,Tensor indices,Tensor out){
  s.call<infini::ops::CausalConv1d>(x,w,state,std::optional<Tensor>{bias},std::optional<Tensor>{},std::optional<Tensor>{},std::optional<Tensor>{indices},out,std::optional<Tensor>{});
 })
 .def("scan",[](Session&s,Tensor out,Tensor x,Tensor dt,Tensor b,Tensor c,Tensor a,Tensor d,Tensor gate,Tensor bias,Tensor state){
  s.call<infini::ops::MambaSelectiveScan>(out,x,dt,b,c,a,d,gate,bias,state);
 })
 .def("attention",[](Session&s,Tensor q,Tensor k,Tensor v,Tensor table,Tensor lens,Tensor cu,double scale,Tensor out){
  if(q->size(0)==1)s.call<infini::ops::PagedAttentionInfinilm>(q,k,v,table,lens,std::optional<Tensor>{},float(scale),out);
  else s.call<infini::ops::PagedAttentionPrefillInfinilm>(q,k,v,table,lens,cu,std::optional<Tensor>{},float(scale),out);
 })
 .def("i8gemm_bias",[](Session&s,Tensor x,Tensor xs,Tensor b,Tensor bs,Tensor y,Tensor bias){s.call<infini::ops::I8Gemm>(y,x,xs,b->permute({1,0}),bs,std::optional<Tensor>{bias});})
 .def("matmul",[](Session&s,Tensor x,Tensor b,Tensor y){s.call<infini::ops::Matmul>(x,b,y);})
 .def("flash",[](Session&s,Tensor q,Tensor k,Tensor v,Tensor lens,Tensor table,Tensor y,double scale){
 const std::optional<Tensor> none;
 s.call<infini::ops::FlashAttnWithKvcache>(q,k,v,none,none,none,none,std::optional<Tensor>{lens},none,none,std::optional<Tensor>{table},none,std::optional<double>{scale},true,std::vector<int64_t>{-1,-1},0.,true,int64_t(0),false,y,none);
 })
 .def("dequant",[](Session&s,Tensor y,Tensor q,Tensor scale,std::optional<Tensor> zero){s.call<infini::ops::PerTensorDequantI8>(y,q,scale,zero);})
 .def("layer_linear",[](Session&s,Tensor x,Tensor w,Tensor ws,std::optional<Tensor> bias,double alpha){
 if(!s.quant_layer){const auto config=nlohmann::json::parse(R"({"format":"int-quantized","config_groups":{"group0":{"weights":{"num_bits":8,"type":"int","strategy":"channel","symmetric":true,"dynamic":false},"input_activations":{"num_bits":8,"type":"int","strategy":"token","symmetric":true,"dynamic":true}}}})");
 s.quant_layer=std::make_unique<quantization::CompressedTensors>(config);}quantization::ParamsMap p{{"weight",w},{"weight_scale",ws}};if(bias)p["bias"]=*bias;
 return layer_capsule(s.quant_layer->forward(*s.rt,p,x,bool(bias),static_cast<float>(alpha)));
 })
 .def("dynamic_linear",[](Session&s,Tensor x,Tensor w,Tensor ws,Tensor y){s.call<infini::ops::DynamicQuantLinearI8>(x,w,ws,y);})
 .def("quant",[](Session&s,Tensor x,Tensor q,Tensor scale){s.call<infini::ops::PerChannelQuantI8>(x,q,scale);})
 .def("gemm",[](Session&s,Tensor x,Tensor weight,Tensor out){s.call<infini::ops::Gemm>(x,weight->permute({1,0}),out);})
 .def("i8gemm",[](Session&s,Tensor x,Tensor xs,Tensor weight,Tensor ws,Tensor out){
  s.call<infini::ops::I8Gemm>(out,x,xs,weight->permute({1,0}),ws,std::optional<Tensor>{});
 });
}
