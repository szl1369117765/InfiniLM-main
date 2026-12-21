#ifdef INFINILM_DTK_STREAM_SIGNAL
#include "hygon_signal.hpp"
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>
#include <stdexcept>

namespace infinilm::runtime::hygon {
namespace {
void check(hipError_t rc) {
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}
}

bool allocate_signal(void **address) {
    const auto rc = hipExtMallocWithFlags(address, sizeof(uint64_t), hipMallocSignalMemory);
    if (rc == hipErrorNotSupported) return false;
    check(rc);
    return true;
}

void reset_signal(void *producer, void *address) {
    check(hipStreamWriteValue32(static_cast<hipStream_t>(producer), address, 0, 0));
}

void submit_signal(void *producer, void *consumer, void *address, uint32_t value) {
    check(hipStreamWriteValue32(static_cast<hipStream_t>(producer), address, value, 0));
    check(hipStreamWaitValue32(static_cast<hipStream_t>(consumer), address, value,
                               hipStreamWaitValueEq, UINT32_MAX));
}

void free_signal(void *address) { check(hipFree(address)); }
} // namespace infinilm::runtime::hygon
#endif
