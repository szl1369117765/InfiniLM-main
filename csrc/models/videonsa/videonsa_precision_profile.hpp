#pragma once

#include <cstdlib>
#include <string_view>

namespace infinilm::models::videonsa {

inline bool uses_frozen_precision_profile() {
    static const bool enabled = [] {
        const auto *profile = std::getenv("INFINILM_VIDEONSA_PRECISION_PROFILE");
        return profile && std::string_view(profile) == "frozen";
    }();
    return enabled;
}

} // namespace infinilm::models::videonsa
