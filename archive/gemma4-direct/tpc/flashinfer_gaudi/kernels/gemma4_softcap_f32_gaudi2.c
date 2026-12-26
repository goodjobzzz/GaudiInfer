// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct final-logit softcap, BF16 -> F32. Scalar lane order avoids
// the TPC float64_pair even/odd packing mismatch in the vector baseline.
#include "ink_math_gaudi2.h"

void main(tensor input, tensor output, float cap)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(input, 0);
    const int begin = start[0] << 7;
    const int finish = end[0] << 7;
    for (int i = begin; i < finish && i < V; ++i) {
        int5 c = {i, 0, 0, 0, 0};
        const float x = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(c, input));
        const float64 y = ink_tanh((float64)(x / cap)) * (float64)cap;
        v_f32_st_tnsr_partial(c, output, y, 0, 0);
    }
}
