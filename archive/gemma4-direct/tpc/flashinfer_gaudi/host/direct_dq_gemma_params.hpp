// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// DirectRuntime SRF ABI for the Gemma-capable author-kernel variants.
// The legacy objects and their 3-float / zero-SRF contracts are unchanged.
struct DirectDqAddRmsNormQuantGemmaParams {
    float epsilon;
    float inverse_width;
    float inverse_range;
    int32_t norm_mode;  // 0: raw Qwen-style weight, add 1; 1: Gemma direct weight, no +1
};
static_assert(sizeof(DirectDqAddRmsNormQuantGemmaParams) == 16,
              "direct Gemma norm SRF ABI must contain four 32-bit words");

struct DirectDqMulQuantActParams {
    int32_t activation_mode;  // 0: legacy pre-activated SiLU input; 1: raw gate GELU-tanh; 2: raw gate SiLU
};
static_assert(sizeof(DirectDqMulQuantActParams) == 4,
              "direct activation SRF ABI must contain one 32-bit word");

template <class Params>
inline std::vector<uint32_t> direct_dq_srf(const Params& params) {
    static_assert(sizeof(Params) % sizeof(uint32_t) == 0, "SRF params must be 32-bit words");
    std::vector<uint32_t> words(sizeof(Params) / sizeof(uint32_t));
    std::memcpy(words.data(), &params, sizeof(Params));
    return words;
}
