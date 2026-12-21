#include "execution/graph/graph.hpp"
#include <cstdlib>
#include "layers/attention/hygon/profile.hpp"
extern "C" int fminit(int) __attribute__((weak));
extern "C" int fmrun(int,const void*,const void*,void*,int,int,int,void*) __attribute__((weak));
extern "C" int fm4_solution(int,int,int,int) __attribute__((weak));
extern "C" int fm4_run(int,const void*,const void*,void*,int,int,int,int,void*) __attribute__((weak));
using FG=infinilm::execution::graph::GraphTensor;
using FC=infinilm::execution::graph::RecordedCall;
#include "none_quantization.hpp"
#include "../../weights/weights.hpp"
#include "../linear/dense.hpp"
#include "runtime/runtime.hpp"
#include <exception>
#include <optional>
#include <stdexcept>

namespace infinilm::layers::linear {
inline infinilm::runtime::Tensor dense_fm(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight, const std::optional<infinilm::runtime::Tensor> &bias,
    float alpha = 1.0F, std::optional<infinilm::runtime::DataType> output_dtype = std::nullopt,
    bool packed = false, infinilm::runtime::Tensor output = {}) {
    const auto dtype = output ? output->dtype() : output_dtype.value_or(input ? input->dtype() : infinilm::runtime::DataType::kFloat32);
    validate_projection(runtime, input, weight, bias, dtype, packed);
    auto shape = input->shape();
    shape.back() = weight->size(packed ? 1 : 0);
    if (output && (output->shape() != shape || output->device() != runtime.device())) {
        throw std::invalid_argument("linear views or runtime do not match");
    }
    if (!output) {
        output = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    }
    const auto packed_weight = packed ? weight : weight->permute({1, 0});
    infinilm::runtime::Size rows = 1;
    for (size_t dim = 0; dim + 1 < input->ndim(); ++dim) {
        rows *= input->size(dim);
    }
    const auto input_view = input->view({rows, packed_weight->size(0)});
    const auto output_view = output->view({rows, packed_weight->size(1)});
    const auto device = runtime.device().type();
    int k=packed_weight->size(0), n=packed_weight->size(1);
    int id=(k==8192 && n==7392)?3223:(k==3696 && n==8192)?3223:(k==1024 && n==8192)?1458:(k==8192 && n==3072)?3242:0;
    // Only specialize pre-transposed local TP8 projections during FM9G decode.
    const bool half = dtype == infinilm::runtime::DataType::kFloat16;
    int plan = 0;
    if (infinilm::hygon::fm4_decode && rows == 4 && id && fm4_solution && fm4_run &&
        runtime.isGraphRecording() && packed && alpha == 1.f &&
        (half || dtype == infinilm::runtime::DataType::kBFloat16) &&
        input_view->is_contiguous() && output_view->is_contiguous() &&
        input->dtype() == dtype && packed_weight->dtype() == dtype &&
        packed_weight->stride(0) == n && packed_weight->stride(1) == 1) {
        plan = fm4_solution(runtime.device().index(), n, k, half);
    }
    if (plan > 0) {
        const int dev = runtime.device().index();
        runtime.addGraphOperator(std::make_shared<FC>(
            [rt=runtime.shared_from_this(), dev,n,k,plan,half,x=FG(runtime,input_view),
             w=FG(runtime,packed_weight),y=FG(runtime,output_view)]() {
                if (fm4_run(dev,x->data(),w->data(),const_cast<std::byte*>(y->data()),
                            n,k,plan,half,reinterpret_cast<void*>(rt->stream())))
                    throw std::runtime_error("FM9G decode projection failed");
            },true));
    } else if (id && fminit && fmrun && infinilm::hygon::fm_capture && infinilm::hygon::enabled("FM_GEMM")
        && input_view->is_contiguous() && output_view->is_contiguous() && input->dtype() == dtype
        && packed_weight->dtype() == dtype && runtime.isGraphRecording() && packed && alpha==1.f && rows==16 && dtype==infinilm::runtime::DataType::kBFloat16 && packed_weight->stride(0)==n && packed_weight->stride(1)==1 && fminit(runtime.device().index()) == 0) {
        int dev=runtime.device().index();
        runtime.addGraphOperator(std::make_shared<FC>(
          [rt=runtime.shared_from_this(),dev,n,k,id,x=FG(runtime,input_view),w=FG(runtime,packed_weight),y=FG(runtime,output_view)](){
              if(fmrun(dev,x->data(),w->data(),const_cast<std::byte*>(y->data()),n,k,id,reinterpret_cast<void*>(rt->stream())))throw std::runtime_error("FM9G GEMM failed");
          },true));
    }else
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(device), input_view, packed_weight,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{alpha},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, output_view);
    INFINILM_TRACE_OP(Gemm, output_view);
    if (bias && plan > 0 && n == 3072 && k == 8192 && infinilm::hygon::fm4_bias
        && bias.value()->is_contiguous() && bias.value()->numel() == 3072
        && bias.value()->dtype() == dtype) {
        auto& slot = *infinilm::hygon::fm4_bias;
        *slot.bias = *bias;
        *slot.projection = output_view;
    } else if (bias) {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(device), output_view, *bias, output_view);
        INFINILM_TRACE_OP(Add, output_view);
    }
    return output;
}


}
namespace infinilm::quantization {

NoneQuantization::NoneQuantization() : NoneQuantization(nlohmann::json()) {}

std::vector<ParamDescriptor> NoneQuantization::get_param_layout(
    size_t in_features, size_t out_features,
    int split_dim, int tp_rank, int tp_size,
    int /*tp_num_heads*/,
    const infinilm::runtime::DataType &dtype,
    bool bias) const {

    if (output_dtype_ && *output_dtype_ != dtype
        && (dtype != infinilm::runtime::DataType::kBFloat16
            || *output_dtype_ != infinilm::runtime::DataType::kFloat32 || bias || split_dim >= 0)) {
        throw std::invalid_argument("mixed dense output requires unsharded BF16 weight, FP32 output and no bias");
    }
    std::vector<ParamDescriptor> descs;
    const bool tensor_parallel = split_dim >= 0;
    descs.push_back({"weight", {out_features, in_features}, dtype, tensor_parallel ? split_dim : 0, tensor_parallel ? tp_rank : 0, tensor_parallel ? tp_size : 1});
    if (bias) {
        const bool column_parallel = split_dim == 0;
        descs.push_back(
            {"bias", {out_features}, dtype, 0, column_parallel ? tp_rank : 0, column_parallel ? tp_size : 1});
    }
    return descs;
}

infinilm::runtime::Tensor NoneQuantization::forward(
    infinilm::runtime::Runtime &runtime,
    const ParamsMap &params,
    const infinilm::runtime::Tensor &input,
    bool has_bias,
    float alpha) const {

    auto weight = params.at("weight");

    std::optional<infinilm::runtime::Tensor> bias_opt;
    if (has_bias) {
        bias_opt = params.at("bias");
    }

    // Validate before either contiguous operation can allocate/copy/submit.
    const auto resolved = output_dtype_.value_or(input ? input->dtype() : infinilm::runtime::DataType::kFloat32);
    infinilm::layers::linear::validate_projection(
        runtime, input, weight, bias_opt, resolved, weight_prepacked_);
    auto input_contiguous = input->contiguous(runtime);

    // Ascend path: weight was pre-packed to [IC, OC] in process_weights_after_loading.
    // Use linear_packed to skip the runtime permute({1,0}).
    if (weight_prepacked_) {
        return infinilm::layers::linear::dense_fm(runtime, input_contiguous, static_cast<infinilm::runtime::Tensor>(weight), bias_opt, alpha, output_dtype_, true);
    }
    return infinilm::layers::linear::dense_fm(runtime, input_contiguous, static_cast<infinilm::runtime::Tensor>(weight->contiguous(runtime)), bias_opt, alpha, output_dtype_, false);
}

std::vector<SplitParam> NoneQuantization::split_params(
    const std::unordered_map<std::string, infinilm::weights::Weight> &params,
    const std::vector<SplitInfo> &splits,
    int narrow_dim,
    int tp_rank, int tp_size, int /*tp_num_heads*/) const {

    std::vector<SplitParam> result;
    auto weight_it = params.find("weight");
    auto bias_it = params.find("bias");
    int weight_narrow_dim = narrow_dim;
    if (weight_prepacked_) {
        if (narrow_dim != 0 && narrow_dim != 1) {
            throw std::invalid_argument(
                "prepacked linear weight split dimension must be 0 or 1");
        }
        weight_narrow_dim = 1 - narrow_dim;
    }

    for (const auto &s : splits) {
        result.push_back({s.prefix + ".weight",
                          infinilm::weights::Weight(
                              weight_it->second->narrow({{static_cast<size_t>(weight_narrow_dim), s.start, s.size}}),
                              weight_narrow_dim, tp_rank, tp_size, s.num_shards)});
        if (bias_it != params.end()) {
            result.push_back({s.prefix + ".bias",
                              infinilm::weights::Weight(
                                  bias_it->second->narrow({{0, s.start, s.size}}),
                                  0, tp_rank, tp_size, s.num_shards)});
        }
    }
    return result;
}

std::shared_ptr<BaseQuantization> NoneQuantization::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, ParamsMap &params, bool pre_transpose, int) const {
    if (!pre_transpose) {
        return nullptr; // No TLS, allocation, submission or success fence.
    }
    runtime.assertOwnerThread();
    if (runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive) {
        throw std::logic_error("dense pre_transpose requires inactive graph state");
    }
    const auto weight_it = params.find("weight");
    auto self = std::const_pointer_cast<BaseQuantization>(shared_from_this());
    infinilm::runtime::Tensor source, permuted, pending;
    if (weight_it != params.end()) {
        source = weight_it->second;
        if (!source || source->device() != runtime.device()) {
            throw std::invalid_argument("pre_transpose Runtime and weight devices differ");
        }
        try {
            permuted = source->permute({1, 0});
            pending = infinilm::runtime::Tensor::empty(runtime, permuted->shape(), permuted->dtype());
            pending->copy_from(runtime, permuted);
            // Only for exclusively owned, single-load device weights. Keep
            // independent packed storage for reloadable and shared weights.
            if ((infinilm::hygon::fm_single_load || infinilm::hygon::enabled("INFINILM_FM_SINGLE_LOAD"))
                && runtime.device().type() == infinilm::runtime::Device::Type::kHygon
                && (source->dtype() == infinilm::runtime::DataType::kBFloat16
                    || source->dtype() == infinilm::runtime::DataType::kFloat16)
                && source->ndim() == 2 && source->is_contiguous()
                && ((source->size(1) == 8192 && (source->size(0) == 7392 || source->size(0) == 3072))
                    || (source->size(0) == 8192 && (source->size(1) == 3696 || source->size(1) == 1024)))) {
                runtime.syncStream();
                auto packed = source->view({source->size(1), source->size(0)});
                packed->copy_from(runtime, pending);
                runtime.syncStream();
                weight_it->second = packed;
            } else {
                weight_it->second = pending;
            }
            weight_prepacked_ = true;
        } catch (...) {
            const auto failure = std::current_exception();
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            std::rethrow_exception(failure);
        }
    }
    return self;
}

} // namespace infinilm::quantization
