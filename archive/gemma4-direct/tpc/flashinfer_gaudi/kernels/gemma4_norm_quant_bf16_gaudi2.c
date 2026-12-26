// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct T=1 RMSNorm (norm*x weight, no +1), optional residual add and
// layer scalar, plus per-row FP8 activation quantization. One program per row.
#include "norm_math_gaudi2.h"
#include "gemma4_moe_common.h"

void main(tensor input, tensor weight, tensor residual, tensor scalar,
          tensor normalized, tensor quantized, tensor scales, tensor out,
          float epsilon, float inverse_width, float inverse_range, int add_residual)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(input, 0);
    const int tiles = H >> 7;
    bfloat128 cached[64];
    for (int row = start[0]; row < end[0]; ++row) {
        float128 sq = {0};
        for (int t = 0; t < tiles; ++t) {
            int5 c = {t << 7, row, 0, 0, 0};
            const bfloat128 x = v_bf16_ld_tnsr_b(c, input);
            cached[t] = x;
            sq = v_bf16_mac_acc32_b(x, x, sq, (e_no_negation) << 1);
        }
        const float64 rrms = positive_rsqrt(row_sum(sq.v1 + sq.v2) * inverse_width + epsilon);
        int5 sc = {0, row, 0, 0, 0};
        const float64 ls = g4m_bf16r((float64)s_f32_ld_g((__global__ float*)gen_addr(sc, scalar)));
        bfloat128 mx = 0;
        for (int t = 0; t < tiles; ++t) {
            int5 c = {t << 7, row, 0, 0, 0};
            int5 wc = {t << 7, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(cached[t]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, weight));
            float64_pair_t nf;
            nf.v1 = (xf.v1 * rrms) * wf.v1;
            nf.v2 = (xf.v2 * rrms) * wf.v2;
            const bfloat128 nb = v_convert_f32_to_bf16_all_b(nf);
            v_bf16_st_tnsr(c, normalized, nb);
            mx = v_bf16_max_b(mx, v_bf16_abs_b(nb));
            // residual_out is the unchanged input stream when no residual is
            // added (input/pre-FF norm), not the normalized activation.
            bfloat128 ov = add_residual ? (nb + v_bf16_ld_tnsr_b(c, residual)) : cached[t];
            const float64_pair_t of = v_convert_bf16_to_f32_all_b(ov);
            v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b((float64_pair_t){of.v1 * ls, of.v2 * ls}));
        }
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mx);
        const float64 maximum = g4m_max64(v_f32_max_b(mf.v1, mf.v2));
        const float64 scale = (maximum + 1.0e-8f) * inverse_range;
        float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scale));
        inv = inv * (2.0f - scale * inv);
        inv = inv * (2.0f - scale * inv);
        inv = inv * (2.0f - scale * inv);
        const bfloat128 invb = v_convert_f32_to_bf16_all_b((float64_pair_t){inv, inv});
        v_f32_st_tnsr_partial(sc, scales, scale, 0, 0);
        for (int t = 0; t < tiles; ++t) {
            int5 c = {t << 7, row, 0, 0, 0};
            const bfloat128 nb = v_bf16_ld_tnsr_b(c, normalized);
            v_f8_st_tnsr_partial(c, quantized, g4m_bf16_to_f8_lo128(nb * invb), 127, 0);
        }
    }
}
