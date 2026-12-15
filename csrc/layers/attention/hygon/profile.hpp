#pragma once
#include <cstdlib>
#include <cstring>

namespace infinilm::hygon {
inline bool enabled(const char *name) {
    const auto value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

inline int split_mode() {
    const auto value = std::getenv("FM_LONG");
    if (!value || !*value) return -1;
    char *end = nullptr;
    const auto mode = std::strtol(value, &end, 10);
    return *end == 0 && mode >= 0 && mode <= 15 ? static_cast<int>(mode) : -1;
}

// Capture runs synchronously on the rank owner thread. Scope the specialization
// to FM9G graphs and the KV write to precisely one matching attention call.
inline thread_local bool fm_capture = false;
inline thread_local const void *written_key = nullptr;
template <typename T> struct ScopedValue {
    T &target;
    T old;
    ScopedValue(T &slot, T value) : target(slot), old(slot) { target = value; }
    ~ScopedValue() { target = old; }
    ScopedValue(const ScopedValue &) = delete;
};
} // namespace infinilm::hygon
