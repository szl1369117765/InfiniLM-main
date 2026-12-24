#include "execution/graph/graph.hpp"
#include <cstdlib>
#include "layers/attention/hygon/profile.hpp"
extern "C" int longinit(int) __attribute__((weak));
extern "C" int longatt(int,const void*,const void*,const void*,void*,const void*,const void*,int,int,float,void*,int) __attribute__((weak));
extern "C" int fma16(const void*,const void*,const void*,void*,const void*,const void*,int,int,float,void*) __attribute__((weak));
extern "C" int fmkv_init(int) __attribute__((weak));
extern "C" int fmkv_write(void*,void*,const void*,int,int,int,void*) __attribute__((weak));
extern "C" int fmkv_run(int,const void*,const void*,const void*,void*,const void*,const void*,int,int,float,void*,int) __attribute__((weak));
using FG=infinilm::execution::graph::GraphTensor;
using FC=infinilm::execution::graph::RecordedCall;
#include "paged_attn.hpp"
#include "../../../execution/submit.hpp"
#include "../attention_checks.hpp"
#include "attention_layer.hpp"

#include "../../../execution/paged_cache_checks.hpp"
#include "../../../execution/submit.hpp"
#include "../../../utils.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <base/flash_attn_varlen_func.h>
#include <base/reshape_and_cache_flash.h>
#include <limits>

namespace infinilm::layers::attention::backends {

PagedAttentionImpl::PagedAttentionImpl(size_t num_heads,
                                       size_t head_size,
                                       float scale,
                                       size_t num_kv_heads,
                                       size_t layer_idx)
    : num_heads_(num_heads),
      head_size_(head_size),
      scale_(scale),
      num_kv_heads_(num_kv_heads),
      layer_idx_(layer_idx),
      head_dim_(head_size) {}

infinilm::runtime::Tensor PagedAttentionImpl::forward(const AttentionLayer &layer,
                                                      const infinilm::runtime::Tensor &query,
                                                      const infinilm::runtime::Tensor &key,
                                                      const infinilm::runtime::Tensor &value,
                                                      infinilm::runtime::Tensor &kv_cache,
                                                      const infinilm::global_state::AttentionMetadata &attn_metadata,
                                                      infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (runtime.device() != query->device() || runtime.device() != kv_cache->device()) {
        throw std::invalid_argument("Paged Attention Runtime and tensor devices differ");
    }
    auto total_sequence_lengths = attn_metadata.total_sequence_lengths;
    auto input_offsets = attn_metadata.input_offsets;
    auto cu_seqlens = attn_metadata.cu_seqlens;
    auto block_tables = attn_metadata.block_tables;
    auto slot_mapping = attn_metadata.slot_mapping;
    ASSERT(block_tables.has_value());
    ASSERT(slot_mapping.has_value());

    // 1. update paged kv cache
    auto [k_total, v_total] = do_kv_cache_update(layer, key, value, kv_cache, slot_mapping.value(), runtime);

    size_t seq_len = query->shape()[0];
    bool is_prefill = (seq_len != total_sequence_lengths.value()->shape()[0]);

    // 2. Compute attention
    const size_t value_head_dim = value->size(value->ndim() - 1);
    infinilm::runtime::Tensor attn_output = infinilm::runtime::Tensor::empty(runtime, {seq_len, num_heads_, value_head_dim}, query->dtype());
    // This physical layout is selected before model construction, for a separate
    // FM9G W8A8 process. Never give compressed pages to the ordinary BF16 reader.
    const bool kv8 = infinilm::hygon::enabled("INFINILM_FM9G_INT8_KV");
    // The compiler performs a disposable eager warmup before recording.
    if (kv8 && (is_prefill || runtime.isGraphRecording() || !infinilm::hygon::fm_capture)) {
        using DT=infinilm::runtime::DataType;
        auto slots=slot_mapping.value();
        const int dev=runtime.device().index();
        auto lens=total_sequence_lengths.value(),table=block_tables.value();
        const auto window=layer.window_size();
        if (!fmkv_init || !fmkv_write || !fmkv_run || unsigned(dev)>=8 ||
            runtime.device().type()!=infinilm::runtime::Device::Type::kHygon ||
            !infinilm::hygon::enabled("INFINILM_FM9G_W8A8_PANEL") ||
            num_heads_!=8 || num_kv_heads_!=8 || head_dim_!=128 || value_head_dim!=128 ||
            window.size()!=2 || window[0]>=0 || !slots->is_contiguous() ||
            (slots->dtype()!=DT::kInt32 && slots->dtype()!=DT::kInt64) || slots->numel()!=seq_len ||
            query->dtype()!=DT::kBFloat16 || query->stride(1)!=128 || query->stride(2)!=1 ||
            k_total->shape()!=infinilm::runtime::Shape{512,256,8,128} ||
            k_total->shape()!=v_total->shape() || !k_total->is_contiguous() || !v_total->is_contiguous() ||
            k_total->dtype()!=DT::kBFloat16 || v_total->dtype()!=DT::kBFloat16)
            throw std::runtime_error("Unsupported FM9G INT8 KV profile");
        const bool wide=slots->dtype()==DT::kInt64;
        if (is_prefill) {
            if (runtime.isGraphRecording() || !infinilm::hygon::enabled("INFINI_Q9_FRESH_PREFILL") ||
                !input_offsets || !cu_seqlens || input_offsets.value()->data()!=cu_seqlens.value()->data() ||
                key->dtype()!=DT::kBFloat16 || value->dtype()!=DT::kBFloat16 ||
                key->size(0)!=seq_len || value->size(0)!=seq_len)
                throw std::runtime_error("FM9G INT8 KV needs fresh unchunked prompts");
            if (fmkv_write(const_cast<std::byte*>(k_total->data()),const_cast<std::byte*>(v_total->data()),
                           slots->data(),seq_len,131072,wide,reinterpret_cast<void*>(runtime.stream())))
                throw std::runtime_error("FM9G INT8 KV prefill failed");
        } else {
            if (!runtime.isGraphRecording() || !infinilm::hygon::fm_capture ||
                !seq_len || seq_len>16 || !table->is_contiguous() || table->dtype()!=DT::kInt32 ||
                !lens->is_contiguous() || lens->dtype()!=DT::kInt32 || fmkv_init(dev)!=0)
                throw std::runtime_error("FM9G INT8 KV needs the TP8 decode graph");
            runtime.addGraphOperator(std::make_shared<FC>(
                [dev,wide,rt=runtime.shared_from_this(),q=FG(runtime,query),k=FG(runtime,k_total),
                 v=FG(runtime,v_total),y=FG(runtime,attn_output),l=FG(runtime,lens),t=FG(runtime,table),
                 ids=FG(runtime,slots),sc=scale_,rows=int(seq_len)](){
                    void* st=reinterpret_cast<void*>(rt->stream());
                    if (fmkv_write(const_cast<std::byte*>(k->data()),const_cast<std::byte*>(v->data()),
                                   ids->data(),rows,131072,wide,st) ||
                        fmkv_run(dev,q->data(),k->data(),v->data(),const_cast<std::byte*>(y->data()),
                                 l->data(),t->data(),q->stride(0),t->stride(0),sc,st,rows))
                        throw std::runtime_error("FM9G INT8 KV decode failed");
                },true));
            return attn_output->view({1,seq_len,num_heads_*value_head_dim});
        }
    }
    if (is_prefill) {
        ASSERT(input_offsets.has_value());
        ASSERT(cu_seqlens.has_value());
        const auto block_width = block_tables.value()->shape().at(1);
        const auto page_size = k_total->shape().at(1);
        const auto max_length = static_cast<size_t>(std::numeric_limits<int64_t>::max());
        if (seq_len > max_length || (page_size != 0 && block_width > max_length / page_size)) {
            throw std::invalid_argument("Paged prefill maximum length exceeds int64");
        }
        const auto max_seqlen_k = block_width * page_size;
        // Fresh Qwen requests only. No prefix sharing or chunked prefill in this profile.
        const char *fresh = std::getenv("INFINI_Q9_FRESH_PREFILL");
        if (fresh && std::string(fresh) == "1"
            && runtime.device().type() == infinilm::runtime::Device::Type::kHygon
            && query->dtype() == key->dtype() && key->dtype() == value->dtype()
            && (query->dtype() == infinilm::runtime::DataType::kBFloat16
                || query->dtype() == infinilm::runtime::DataType::kFloat16)
            && key->size(0) == seq_len && value->size(0) == seq_len
            && input_offsets.value()->data() == cu_seqlens.value()->data()) {
        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Config::Automatic(),
            query, key, value, input_offsets.value(), input_offsets.value(),
            std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{},
            static_cast<int64_t>(seq_len), static_cast<int64_t>(seq_len),
            0.0, std::optional<double>{scale_}, true, layer.window_size(), 0.0, false, false,
            attn_output, std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{});
        } else {
        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Config::Automatic(),
            query, k_total, v_total, input_offsets.value(), cu_seqlens.value(),
            std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{block_tables.value()},
            static_cast<int64_t>(seq_len), static_cast<int64_t>(max_seqlen_k),
            0.0, std::optional<double>{scale_}, true, layer.window_size(), 0.0, false, false,
            attn_output, std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{});
        }
        INFINILM_TRACE_OP(MultiheadAttentionVarlen, attn_output);
    } else {
        ASSERT(query->ndim() == 3 && attn_output->shape() == query->shape());
        const auto kv_query = query->unsqueeze(1);
        const auto kv_output = attn_output->unsqueeze(1);
        const auto kv_window = layer.window_size();
        const auto kv_bound = infinilm::layers::attention::detail::check_kvcache(
            runtime, kv_output, kv_query, k_total, v_total, total_sequence_lengths.value(), block_tables.value(),
            std::nullopt, attn_metadata.logical_kv_upper_bound);
        using DT = infinilm::runtime::DataType;
        const auto &table = block_tables.value();
        const int dev = runtime.device().index();
        const auto width = table->size(1);
        const bool small = width == 1 && fma16 && infinilm::hygon::enabled("FM_SHORT_256");
        const int selected = infinilm::hygon::split_mode();
        const int mode = selected == 2 && infinilm::hygon::fm_long_decode &&
            !infinilm::hygon::enabled("INFINILM_FM9G_STANDARD_SPLIT") ? 16 : selected;
        if (infinilm::hygon::fm_capture && runtime.isGraphRecording() && unsigned(dev) < 8
            && seq_len == 16 && num_heads_ == 8 && num_kv_heads_ == 8 && value_head_dim == 128
            && head_dim_ == 128 && kv_window.size() == 2 && kv_window[0] < 0
            && table->is_contiguous() && table->dtype() == DT::kInt32 && width >= 1 && width <= 32
            && query->dtype() == DT::kBFloat16 && query->stride(1) == 128 && query->stride(2) == 1
            && k_total->size(1) == 256 && k_total->size(2) == 8 && k_total->size(3) == 128
            && k_total->is_contiguous() && v_total->is_contiguous() && k_total->shape() == v_total->shape()
            && k_total->dtype() == DT::kBFloat16 && v_total->dtype() == DT::kBFloat16
            && total_sequence_lengths.value()->is_contiguous() && total_sequence_lengths.value()->dtype() == DT::kInt32
            && (small || (mode >= 0 && longinit && longatt && longinit(dev) == 0))) {
            runtime.addGraphOperator(std::make_shared<FC>(
               [dev,mode,small,rt=runtime.shared_from_this(),q=FG(runtime,query),k=FG(runtime,k_total),v=FG(runtime,v_total),
               y=FG(runtime,attn_output),l=FG(runtime,total_sequence_lengths.value()),t=FG(runtime,block_tables.value()),sc=scale_](){
                 if (small ? fma16(q->data(),k->data(),v->data(),const_cast<std::byte*>(y->data()),l->data(),t->data(),q->stride(0),t->stride(0),sc,reinterpret_cast<void*>(rt->stream()))
                           : longatt(dev,q->data(),k->data(),v->data(),const_cast<std::byte*>(y->data()),l->data(),t->data(),q->stride(0),t->stride(0),sc,reinterpret_cast<void*>(rt->stream()),mode))
                     throw std::runtime_error("FM9G attention launch failed");
               },true));
            return attn_output->view({1,seq_len,num_heads_*value_head_dim});
        }
        infini::ops::FlashAttnWithKvcacheConfig kv_config(kv_bound);
        kv_config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
        const std::optional<infinilm::runtime::Tensor> kv_none;
        infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly, kv_config,
            kv_query, k_total, v_total, kv_none, kv_none, kv_none, kv_none,
            std::optional<infinilm::runtime::Tensor>{total_sequence_lengths.value()}, kv_none, kv_none,
            std::optional<infinilm::runtime::Tensor>{block_tables.value()}, kv_none,
            std::optional<double>{scale_}, true, kv_window, double{0.0}, true,
            int64_t{0}, false, kv_output, kv_none);
        INFINILM_TRACE_OP(MhaKVCache, kv_output);
    }
    attn_output = attn_output->view({1, seq_len, num_heads_ * value_head_dim});
    return attn_output;
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> PagedAttentionImpl::do_kv_cache_update(const AttentionLayer &layer,
                                                                                                        const infinilm::runtime::Tensor key,
                                                                                                        const infinilm::runtime::Tensor value,
                                                                                                        infinilm::runtime::Tensor &kv_cache,
                                                                                                        const infinilm::runtime::Tensor slot_mapping,
                                                                                                        infinilm::runtime::Runtime &runtime) const {
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    v_cache_layer = v_cache_layer->narrow({{3, 0, value->size(value->ndim() - 1)}});
    const auto &paged_mapping = slot_mapping;
    const auto paged_config = infinilm::execution::paged_cache_checks::validate(
        runtime, k_cache_layer, v_cache_layer, key, value, paged_mapping);
    if (runtime.isGraphRecording() && infinilm::hygon::written_key
        && key->data() == infinilm::hygon::written_key) {
        return {k_cache_layer, v_cache_layer};
    }
    if (paged_config) {
        const auto paged_tokens = paged_mapping->size(0);
        const infini::ops::Tensor paged_scale{nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
        const std::string paged_mode{"auto"};
        for (infinilm::runtime::Size paged_start = 0; paged_start < paged_tokens;) {
            const auto paged_count = std::min<infinilm::runtime::Size>(32768, paged_tokens - paged_start);
            auto paged_key = key->narrow({{0, paged_start, paged_count}});
            auto paged_value = value->narrow({{0, paged_start, paged_count}});
            auto paged_slots = paged_mapping->narrow({{0, paged_start, paged_count}});
            infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
                runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *paged_config,
                paged_key, paged_value, paged_slots, paged_scale, paged_scale, paged_mode, k_cache_layer, v_cache_layer);
            INFINILM_TRACE_OP(PagedCaching, k_cache_layer);
            paged_start += paged_count;
        }
    }

    return {k_cache_layer, v_cache_layer};
}
} // namespace infinilm::layers::attention::backends
