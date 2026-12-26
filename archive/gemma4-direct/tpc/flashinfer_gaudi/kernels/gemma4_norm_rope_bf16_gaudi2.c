// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct per-head RMSNorm (+ optional HF rotate_half RoPE), D=256/512.
#include "norm_math_gaudi2.h"
#include "gemma4_moe_common.h"

void main(tensor input, tensor weight, tensor cos, tensor sin, tensor output,
          float epsilon, int apply_rope, int use_weight, int head_offset)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(input, 0);
    const int H = get_dim_size(input, 1);
    const int hdim = D >> 1;
    const int tiles = D >> 7;
    bfloat128 cached[4];
    for (int h = head_offset + start[0]; h < head_offset + end[0]; ++h) {
        float128 sq = {0};
        for (int t = 0; t < tiles; ++t) {
            int5 c = {t << 7, h, 0, 0, 0};
            const bfloat128 x = v_bf16_ld_tnsr_b(c, input);
            cached[t] = x;
            sq = v_bf16_mac_acc32_b(x, x, sq, (e_no_negation) << 1);
        }
        const float64 rrms = positive_rsqrt(row_sum(sq.v1 + sq.v2) * (1.0f / D) + epsilon);
        for (int t = 0; t < tiles; ++t) {
            int5 c = {t << 7, h, 0, 0, 0};
            int5 wc = {t << 7, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(cached[t]);
            float64_pair_t nf;
            nf.v1 = xf.v1 * rrms;
            nf.v2 = xf.v2 * rrms;
            if (use_weight) {
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, weight));
                nf.v1 *= wf.v1;
                nf.v2 *= wf.v2;
            }
            const bfloat128 nb = v_convert_f32_to_bf16_all_b(nf);
            v_bf16_st_tnsr(c, output, nb);
        }
        if (apply_rope) {
            // Scalar correctness baseline: vector BF16 table loads currently
            // preserve values but not the lane pairing expected by rotate_half.
            for (int i = 0; i < hdim; ++i) {
                int5 ac = {i, h, 0, 0, 0};
                int5 bc = {i + hdim, h, 0, 0, 0};
                int5 tc = {i, 0, 0, 0, 0};
                const float a = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ac, output));
                const float b = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, output));
                const float c = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(tc, cos));
                const float s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(tc, sin));
                const float64 y0 = (float64)(a * c - b * s);
                const float64 y1 = (float64)(b * c + a * s);
                v_bf16_st_tnsr_partial(ac, output, v_convert_f32_to_bf16_all_b((float64_pair_t){y0, y0}), 0, 0);
                v_bf16_st_tnsr_partial(bc, output, v_convert_f32_to_bf16_all_b((float64_pair_t){y1, y1}), 0, 0);
            }
        }
    }
    (void)H;
}
