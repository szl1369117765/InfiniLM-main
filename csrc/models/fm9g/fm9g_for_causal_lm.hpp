#pragma once

#include "../../layers/common_modules.hpp"
#include "../../layers/attention/hygon/profile.hpp"
#include <cmath>
#include <exception>
#include <memory>

namespace infinilm::models::fm9g {

// FM9GAttention: extends shared Attention, sets MuP alpha on o_proj
class FM9GAttention : public infinilm::layers::attention::Attention {
public:
    FM9GAttention(infinilm::runtime::Runtime &runtime,
                  std::shared_ptr<infinilm::config::ModelConfig> model_config,
                  size_t layer_idx,
                  const engine::distributed::RankInfo &rank_info,
                  backends::AttentionBackend attention_backend,
                  const layers::moe::EPConfig &ep_config)
        : Attention(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config) {
        try {
            float scale_depth = model_config->get_or<float>("scale_depth", 1.0f);
            if (scale_depth != 1.0f) {
                size_t num_hidden_layers = model_config->get<size_t>("num_hidden_layers");
                float scale_output = scale_depth / std::sqrt(static_cast<float>(num_hidden_layers));
                o_proj_->set_alpha(scale_output);
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
};

// FM9GMLP: extends shared MLP, sets MuP alpha on down_proj
class FM9GMLP : public infinilm::layers::mlp::MLP {
public:
    FM9GMLP(infinilm::runtime::Runtime &runtime,
            std::shared_ptr<infinilm::config::ModelConfig> model_config,
            size_t layer_idx,
            const engine::distributed::RankInfo &rank_info,
            backends::AttentionBackend attention_backend,
            const layers::moe::EPConfig &ep_config)
        : MLP(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config) {
        try {
            float scale_depth = model_config->get_or<float>("scale_depth", 1.0f);
            if (scale_depth != 1.0f) {
                size_t num_hidden_layers = model_config->get<size_t>("num_hidden_layers");
                float scale_down = scale_depth / std::sqrt(static_cast<float>(num_hidden_layers));
                down_proj_->set_alpha(scale_down);
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &rt,
                                      const infinilm::runtime::Tensor &x) const {
        if (!infinilm::hygon::fm_fuse_activation() || !rt.isGraphRecording() || x->numel()!=16*8192)
            return MLP::forward(rt,x);
        auto input=x;
        auto gate=gate_up_proj_->forward(rt,input);
        auto shape=gate->shape();
        if (shape.empty() || shape.back()!=7392 || gate->numel()!=16*7392)
            throw std::logic_error("Unexpected FM9G MLP projection");
        shape.back()=3696;
        // Shape-only view. The down projection consumes both halves via the
        // deferred activation, with no partially initialized intermediate.
        auto view=gate->view({2,16,3696})->narrow({{0,0,1}})->view(shape);
        infinilm::hygon::FMActivation producer{&gate,nullptr,nullptr,0.f};
        infinilm::hygon::ScopedValue<infinilm::hygon::FMActivation*> guard(
            infinilm::hygon::fm_activation,&producer);
        auto y=down_proj_->forward(rt,view);
        if (!producer.consumed) throw std::logic_error("FM9G gated activation was not consumed");
        return y;
    }
};

using DecoderBase = infinilm::layers::causal_lm_templates::TextDecoderLayer<FM9GAttention, FM9GMLP>;
class FM9GDecoderLayer final : public DecoderBase {
    using Tensor = infinilm::runtime::Tensor;
public:
    using DecoderBase::DecoderBase;
    std::tuple<Tensor,Tensor> forward(const Tensor &positions, Tensor &x, Tensor &residual,
                                      infinilm::global_state::ForwardContext &context) {
        if (!infinilm::hygon::fm_fuse_activation() || !context.runtime ||
            !context.runtime->isGraphRecording() || !x || x->numel()!=16*8192)
            return DecoderBase::forward(positions,x,residual,context);
        auto project = [&](auto &norm, auto op) {
            if (!residual) {
                norm->forward_inplace(*context.runtime,x,residual);
                return op();
            }
            Tensor weight=norm->weight();
            infinilm::hygon::FMActivation producer{&x,&residual,&weight,float(norm->eps())};
            infinilm::hygon::ScopedValue<infinilm::hygon::FMActivation*> guard(
                infinilm::hygon::fm_activation,&producer);
            auto result=op();
            if (!producer.consumed) throw std::logic_error("FM9G normalization was not consumed");
            return result;
        };
        x=project(input_layernorm_,[&]{return self_attn_->forward(positions,x,context);});
        x=project(post_attention_layernorm_,[&]{return mlp_->forward(*context.runtime,x);});
        return {x,residual};
    }
};

using FM9GModel = infinilm::layers::causal_lm_templates::TextModel<FM9GDecoderLayer, true>;

// FM9GForCausalLM: extends TextCausalLM, sets MuP alpha on lm_head
class FM9GForCausalLM : public infinilm::layers::causal_lm_templates::TextCausalLM<FM9GModel, true> {
public:
    FM9GForCausalLM(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config)
        : TextCausalLM<FM9GModel, true>(runtime, model_config, rank_info, attention_backend, ep_config) {
        try {
            if (model_config->get_config_json().contains("dim_model_base")) {
                float dim_model_base = model_config->get<float>("dim_model_base");
                size_t hidden_size = model_config->get<size_t>("hidden_size");
                float scale_lm_head = dim_model_base / static_cast<float>(hidden_size);
                if (this->lm_head_) {
                    this->lm_head_->set_alpha(scale_lm_head);
                }
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
};

} // namespace infinilm::models::fm9g

namespace infinilm::models::fm9g {

std::shared_ptr<infinilm::config::ModelConfig> create_fm9g_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::fm9g
