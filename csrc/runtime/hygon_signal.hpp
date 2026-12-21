#pragma once
#include <cstdint>

// Isolate DTK HIP headers from InfiniRT's CUDA-compatible runtime headers.
namespace infinilm::runtime::hygon {
bool allocate_signal(void **address);
void reset_signal(void *producer, void *address);
void submit_signal(void *producer, void *consumer, void *address, uint32_t value);
void free_signal(void *address);
} // namespace infinilm::runtime::hygon
