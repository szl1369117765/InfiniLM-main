#pragma once
#include <ATen/dlpack.h>
#include "layers/quantization/compressed_tensors.hpp"
struct LayerDlpack {
 DLManagedTensor managed{};
 infinilm::runtime::Tensor tensor;
 std::vector<int64_t> shape,strides;
 explicit LayerDlpack(infinilm::runtime::Tensor value):tensor(std::move(value)){
  for(auto x:tensor->shape())shape.push_back(x);for(auto x:tensor->strides())strides.push_back(x);
  using D=infinilm::runtime::DataType;DLDataType dtype{};dtype.lanes=1;
  if(tensor->dtype()==D::kFloat16){dtype.code=kDLFloat;dtype.bits=16;}
  else if(tensor->dtype()==D::kBFloat16){dtype.code=kDLBfloat;dtype.bits=16;}
  else if(tensor->dtype()==D::kFloat32){dtype.code=kDLFloat;dtype.bits=32;}
  else throw std::invalid_argument("Unsupported DLPack output type");
  managed.dl_tensor={const_cast<std::byte*>(tensor->data()),{kDLROCM,tensor->device().index()},int(shape.size()),dtype,shape.data(),strides.data(),0};
  managed.manager_ctx=this;managed.deleter=[](DLManagedTensor*p){delete static_cast<LayerDlpack*>(p->manager_ctx);};
 }
};
inline py::capsule layer_capsule(infinilm::runtime::Tensor tensor){
 auto value=std::make_unique<LayerDlpack>(std::move(tensor));
 py::capsule result(&value->managed,"dltensor",[](PyObject*p){if(PyCapsule_IsValid(p,"dltensor")){auto*d=static_cast<DLManagedTensor*>(PyCapsule_GetPointer(p,"dltensor"));d->deleter(d);}});
 value.release();return result;
}
