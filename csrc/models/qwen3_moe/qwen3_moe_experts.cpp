#include "qwen3_moe_experts.hpp"
#include "../../execution/submit.hpp"
#include <base/cast.h>
#if __has_include("base/qwen3_route_config.h")
#include "base/qwen3_route_config.h"
#endif
#include <base/deepseek_v4_w8a8_experts.h>
#include <limits>
#include <cstdlib>
#include <cstring>
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include <exception>

#include "../../config/model_config.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>

#include <optional>
#include <string>

namespace infinilm::models::qwen3_moe {

// Weak binding leaves older InfiniOps releases usable with ordinary row-major
// Qwen weights. Enabling the panel path requires matching Hygon kernels.
extern "C" int infinilm_qwen3_w8a8_panel_v1(unsigned, const void*, const void*, void*, void*) __attribute__((weak));

Qwen3MoeExperts::~Qwen3MoeExperts() {
    if (packed_) {
        (void)infinilm_qwen3_w8a8_panel_v1(2, w1_->data(), w2_->data(), nullptr, nullptr);
    }
}

void Qwen3MoeExperts::process_weights_after_loading(runtime::Runtime &rt, bool) {
    if (!is_w8a8() || !pack_eligible_ || packed_) return;
    const auto *enable = std::getenv("INFINIOPS_QWEN3_W8A8_PANEL");
    if (!enable || std::strcmp(enable, "1") != 0) return;
    const auto *grouped = std::getenv("INFINIOPS_QWEN3_W8A8_GROUPED");
    if (grouped && std::strcmp(grouped, "0") == 0) return;
    if (!infinilm_qwen3_w8a8_panel_v1 || rt.device().type() != runtime::Device::Type::kHygon
        || !w1_->is_contiguous() || !w2_->is_contiguous()
        || w1_->shape() != runtime::Shape{128, 384, 4096}
        || w2_->shape() != runtime::Shape{128, 4096, 192}
        || w1_->dtype() != runtime::DataType::kInt8 || w2_->dtype() != runtime::DataType::kInt8) {
        throw std::runtime_error("Qwen3 W8A8 panel layout requires a matching InfiniOps build and TP8 matrices");
    }
    auto temp = runtime::Tensor::empty(rt, {6 * 1024 * 1024}, runtime::DataType::kInt8);
    const int rc = infinilm_qwen3_w8a8_panel_v1(1, w1_->data(), w2_->data(), temp->data(), rt.stream());
    if (rc != 0) throw std::runtime_error("Qwen3 W8A8 panel packing failed " + std::to_string(rc));
    packed_ = true;
}

Qwen3MoeExperts::Qwen3MoeExperts(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                 const engine::distributed::RankInfo &rank_info, const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {

        using runtime::DataType;
        using runtime::Tensor;
        const bool quantized = model_config->get_quant_scheme() == quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8;
        if (quantized && (runtime.device().type() != runtime::Device::Type::kHygon
                          || model_config->get_dtype() != DataType::kBFloat16
                          || ep_config.backend != layers::moe::EPBackend::Disabled)) {
            throw std::invalid_argument("Qwen3MoE W8A8 requires Hygon, BF16 activations and tensor parallelism without EP");
        }
        const auto dtype = quantized ? DataType::kInt8 : model_config->get_dtype();
        const int tp_rank = rank_info.tp_rank;
        tp_size_ = rank_info.tp_size;

        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");

        ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
        if (tp_size_ <= 0 || intermediate_size % static_cast<size_t>(tp_size_) != 0) {
            throw std::invalid_argument("Qwen3MoE expert intermediate size must be divisible by TP size");
        }
        intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(tp_size_);

        w1_ = infinilm::weights::Weight(runtime, {num_experts_, 2 * intermediate_size_per_partition_, hidden_size_}, dtype);
        this->bind_derived_weight("w1", w1_);
        w2_ = infinilm::weights::Weight(runtime, {num_experts_, hidden_size_, intermediate_size_per_partition_}, dtype);
        this->bind_derived_weight("w2", w2_);

        if (quantized) {
            pack_eligible_ = tp_size_ == 8 && num_experts_ == 128 && num_experts_per_tok_ == 8
                             && hidden_size_ == 4096 && intermediate_size_per_partition_ == 192
                             && model_config->get_or<std::string>("model_type", "") == "qwen3_moe"
                             && model_config->get_or<size_t>("num_hidden_layers", 0) == 94;
            tp_comm_ = rank_info.comm;
            gate_up_scale_ = Tensor::empty_parameter(runtime, {num_experts_, 2 * intermediate_size_per_partition_, 1}, DataType::kFloat32);
            down_scale_ = Tensor::empty_parameter(runtime, {num_experts_, hidden_size_, 1}, DataType::kFloat32);
        }

        for (size_t expert = 0; expert < num_experts_; ++expert) {
            auto gate_weight = w1_
                                   ->narrow({{0, expert, 1}, {1, 0, intermediate_size_per_partition_}})
                                   ->squeeze(0);
            auto up_weight = w1_
                                 ->narrow({{0, expert, 1}, {1, intermediate_size_per_partition_, intermediate_size_per_partition_}})
                                 ->squeeze(0);
            auto down_weight = w2_
                                   ->narrow({{0, expert, 1}})
                                   ->squeeze(0);

            const std::string prefix = std::to_string(expert) + ".";
            this->bind_weight(
                prefix + "gate_proj.weight",
                infinilm::weights::Weight(gate_weight, 0, tp_rank, tp_size_));
            this->bind_weight(
                prefix + "up_proj.weight",
                infinilm::weights::Weight(up_weight, 0, tp_rank, tp_size_));
            this->bind_weight(
                prefix + "down_proj.weight",
                infinilm::weights::Weight(down_weight, 1, tp_rank, tp_size_));
            if (quantized) {
                // Column-parallel gate/up split the scales like the output rows.
                // Down is row-parallel, so each rank needs every output scale.
                const auto local = intermediate_size_per_partition_;
                const auto scales = gate_up_scale_->narrow({{0, expert, 1}})->squeeze(0);
                bind_weight(prefix + "gate_proj.weight_scale",
                            weights::Weight(scales->narrow({{0, 0, local}}), 0, tp_rank, tp_size_));
                bind_weight(prefix + "up_proj.weight_scale",
                            weights::Weight(scales->narrow({{0, local, local}}), 0, tp_rank, tp_size_));
                bind_weight(prefix + "down_proj.weight_scale",
                            weights::Weight(down_scale_->narrow({{0, expert, 1}})->squeeze(0)));
            }
        }
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::layers::moe::MoeWeights Qwen3MoeExperts::moe_weights(infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (is_w8a8()) {
        throw std::logic_error("Quantized Qwen3MoE experts cannot be used as floating-point weights");
    }
    if (w1_->device() != runtime.device() || w2_->device() != runtime.device()) {
        throw std::invalid_argument("Legacy MoE packed weights device mismatch");
    }
    return {static_cast<infinilm::runtime::Tensor>(w1_), static_cast<infinilm::runtime::Tensor>(w2_)};
}

runtime::Tensor Qwen3MoeExperts::forward_w8a8(runtime::Runtime &rt, const runtime::Tensor &input,
                                                const runtime::Tensor &scores, const runtime::Tensor &ids) const {
    rt.assertOwnerThread();
    const bool fused = packed_ && input && scores && ids && input->shape()==runtime::Shape{4,4096}
        && scores->shape()==runtime::Shape{4,128} && scores->dtype()==runtime::DataType::kBFloat16
        && ids->dtype()==runtime::DataType::kInt64 && num_experts_per_tok_==8;
    if (!is_w8a8() || !input || !scores || !ids || input->ndim() != 2 || input->size(1) != hidden_size_
        || ids->shape() != runtime::Shape{input->size(0), num_experts_per_tok_} || (!fused && scores->shape() != ids->shape())
        || (ids->dtype() != runtime::DataType::kInt32 && ids->dtype() != runtime::DataType::kInt64)
        || (!fused && scores->dtype() != runtime::DataType::kFloat32)) {
        throw std::invalid_argument("Invalid Qwen3MoE W8A8 input or top-k routing");
    }
    auto indices = ids;
    auto out = runtime::Tensor::empty(rt, input->shape(), input->dtype());
    using Cast = infini::ops::Cast;
    using Experts = infini::ops::DeepseekV4W8a8Experts;
    const auto policy = execution::RecordingPolicy::DeviceOnly;
    if (ids->dtype() == runtime::DataType::kInt32) {
        indices = runtime::Tensor::empty(rt, ids->shape(), runtime::DataType::kInt64);
        execution::submit<Cast>(rt, policy, Cast::DefaultConfig(rt.device().type()), ids, indices);
    }
    // Reuse the routed INT8 SwiGLU kernel with Qwen's own softmax top-k weights.
    // Qwen has no finite activation clamp or extra routed output multiplier.
    const auto& base = Experts::DefaultConfig(rt.device().type());
    const infini::ops::Config* config = &base;
#if __has_include("base/qwen3_route_config.h")
    infini::ops::Qwen3RouteConfig route;
    if (fused) {
        route.set_implementation_index(base.implementation_index());
        config = &route;
    }
#endif
    execution::submit<Experts>(rt, policy, *config,
                               input, scores, indices, w1_.tensor(), gate_up_scale_, w2_.tensor(), down_scale_,
                               static_cast<double>(std::numeric_limits<float>::max()), std::optional<double>{1.0}, out);
    if (tp_size_ > 1) {
        engine::distributed::allreduce_(rt, out, out, infinicclSum, tp_comm_);
    }
    return out;
}

} // namespace infinilm::models::qwen3_moe
