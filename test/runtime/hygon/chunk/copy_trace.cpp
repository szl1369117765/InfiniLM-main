// DTK 26.10 HIP_OPS uses a union for bytes and callback data. Read the
// actual byte count at HIP API submission (including graph capture).
// Activity records supply the queue, copy kind, and device timestamps only.
#include <hip/hip_runtime_api.h>
#include <roctracer/roctracer_hip.h>
#include <cstdint>

namespace {
struct CopyProbe {
    hipStream_t stream;
    const void *host;
    void *device;
    size_t bytes;
    unsigned calls;
};

thread_local CopyProbe probe{};

void copyApi(uint32_t domain, uint32_t op, const void *payload, void *) {
    if (!probe.host || domain != ACTIVITY_DOMAIN_HIP_API ||
        op != HIP_API_ID_hipMemcpyAsync) return;
    const auto *api = static_cast<const hip_api_data_t *>(payload);
    if (api->phase != ACTIVITY_API_PHASE_ENTER) return;
    const auto &args = api->args.hipMemcpyAsync;
    if (args.stream == probe.stream && args.src == probe.host &&
        args.dst == probe.device && (args.kind == hipMemcpyHostToDevice ||
                                     args.kind == hipMemcpyDefault)) {
        ++probe.calls;
        probe.bytes = args.sizeBytes;
    }
}
} // namespace

extern "C" int traceCopies8(int enable) {
    if (enable) {
        return roctracer_enable_op_callback(ACTIVITY_DOMAIN_HIP_API,
                                            HIP_API_ID_hipMemcpyAsync, copyApi, nullptr);
    }
    return roctracer_disable_op_callback(ACTIVITY_DOMAIN_HIP_API, HIP_API_ID_hipMemcpyAsync);
}

extern "C" void beginCopy8(hipStream_t stream, const void *host, void *device) {
    probe = {stream, host, device, 0, 0};
}

extern "C" size_t endCopy8(unsigned count) {
    const size_t bytes = probe.calls == count ? probe.bytes : 0;
    probe = {};
    return bytes;
}
