#pragma once
#include "runtime/runtime.hpp"

namespace infinilm::quantization {
#if defined(__GNUC__) && defined(__linux__)
extern "C" int fm9g_transform_i8(const void *, void *, int, int, bool, void *) __attribute__((weak));
#endif
inline runtime::Tensor fm9g_reorder(runtime::Runtime &rt, const runtime::Tensor &w, bool pack) {
#if defined(__GNUC__) && defined(__linux__)
    auto dst = runtime::Tensor::empty(rt, w->shape(), w->dtype());
    if (fm9g_transform_i8 && !rt.isGraphRecording() &&
        !fm9g_transform_i8(w->data(), const_cast<std::byte *>(dst->data()),
                            w->size(0), w->size(1), pack, reinterpret_cast<void *>(rt.stream())))
        return dst;
#endif
    throw std::runtime_error("FM9G INT8 layout conversion unavailable");
}
}
