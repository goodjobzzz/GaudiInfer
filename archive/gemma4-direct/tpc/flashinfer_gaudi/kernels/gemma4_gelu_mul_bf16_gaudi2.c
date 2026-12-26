// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct dense MLP GELU-tanh(gate) * up, BF16 output.
#include "gemma4_moe_common.h"

void main(tensor gate, tensor up, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(gate, 0);
    for (int grp = start[0]; grp < end[0]; ++grp) {
        const int base = grp << 7;
        if (base >= F) continue;
        int5 c = {base, 0, 0, 0, 0};
        const float64_pair_t g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, gate));
        const float64_pair_t u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, up));
        float64_pair_t y;
        y.v1 = g4m_gelu_tanh(g.v1) * g4m_bf16r(u.v1);
        y.v2 = g4m_gelu_tanh(g.v2) * g4m_bf16r(u.v2);
        if (F - base < 128) {
            v_bf16_st_tnsr_partial(c, output, v_convert_f32_to_bf16_all_b(y), F - base - 1, 0);
        } else {
            v_bf16_st_tnsr(c, output, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
