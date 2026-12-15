#include "layers/quantization/compressed_tensors.hpp"
#include "layers/quantization/none_quantization.hpp"
#include "base/i8_gemm.h"
#include "base/per_channel_quant_i8.h"
#include "base/per_tensor_dequant_i8.h"
#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
using namespace infinilm;
using namespace infinilm::runtime;
using namespace infinilm::quantization;
static thread_local std::string reason;
extern "C" const char* error10(){return reason.c_str();}
struct Case {
 std::shared_ptr<Runtime> r=Runtime::create({Device::Type::kHygon,0});
 Tensor x,q,s,y,d,scale;
 ParamsMap bf,i8;
 NoneQuantization plain;
 CompressedTensors ct{nlohmann::json::parse(R"({"format":"int-quantized","config_groups":{"group0":{"weights":{"num_bits":8,"type":"int","strategy":"channel","symmetric":true,"dynamic":false},"input_activations":{"num_bits":8,"type":"int","strategy":"token","symmetric":true,"dynamic":true}}}})")};
 Case(size_t m,size_t k,size_t n){
   x=Tensor::empty(*r,{m,k},DataType::kBFloat16);
   q=Tensor::empty(*r,{m,k},DataType::kInt8);
   s=Tensor::empty(*r,{m,1},DataType::kFloat32);
   scale=Tensor::empty(*r,{1},DataType::kFloat32);
   d=Tensor::empty(*r,{m,k},DataType::kBFloat16);
   bf["weight"]=Tensor::empty(*r,{n,k},DataType::kBFloat16);
   i8["weight"]=Tensor::empty(*r,{n,k},DataType::kInt8);
   i8["weight_scale"]=Tensor::empty(*r,{n,1},DataType::kFloat32);
 }
 void* call(int mode){
   if(mode==0)y=plain.forward(*r,bf,x,false,1.f);
   if(mode==1)y=ct.forward(*r,i8,x,false,1.f);
   if(mode==2){
     using Q=infini::ops::PerChannelQuantI8;
     execution::submit<Q>(*r,execution::RecordingPolicy::AllowHostReplay,Q::DefaultConfig(r->device().type()),x,q,s);
     return q->data();
   }
   if(mode==3){
     using D=infini::ops::PerTensorDequantI8;
     execution::submit<D>(*r,execution::RecordingPolicy::AllowHostReplay,D::DefaultConfig(r->device().type()),d,q,scale,std::optional<Tensor>{});
     return d->data();
   }
   if(mode==4){
     using G=infini::ops::I8Gemm;
     if(!y)y=Tensor::empty(*r,{x->size(0),i8.at("weight")->size(0)},DataType::kBFloat16);
     auto b=i8.at("weight")->permute({1,0});
     execution::submit<G>(*r,execution::RecordingPolicy::AllowHostReplay,G::DefaultConfig(r->device().type()),y,q,s,b,i8.at("weight_scale"),std::optional<Tensor>{});
   }
   if(mode==5){
     auto bad=i8;
     bad.at("weight")=i8.at("weight")->permute({1,0});
     y=ct.forward(*r,bad,x,false,1.f);
   }
   return y->data();
 }
};
extern "C" Case* start10(int m,int k,int n,void** ptr){
 try{
   auto c=std::make_unique<Case>(m,k,n);
   *ptr++=(void*)c->r->stream();
   for(auto a:{c->x,c->bf.at("weight"),c->i8.at("weight"),c->i8.at("weight_scale"),c->q,c->s,c->scale}) *ptr++=a->data();
   return c.release();
 }catch(std::exception& e){reason=e.what();return nullptr;}
}
extern "C" void* run10(Case* c,int mode){
 try{return c->call(mode);}catch(std::exception& e){reason=e.what();return nullptr;}
}
extern "C" void end10(Case* c){c->r->syncStream();delete c;}
