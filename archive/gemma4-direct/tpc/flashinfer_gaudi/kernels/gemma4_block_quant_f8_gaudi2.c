// SPDX-License-Identifier: Apache-2.0
// Gemma 4 A4B per-128-column BF16 -> FP8 E4M3 (fp8_143) activation quantizer.
// Tensors (dim 0 fastest): x BF16[H,M], q F8[H,M], scales F32[ceil(H/128),M].
// Index space: [M]. One TPC owns a complete row, so adjacent 128-byte code
// stores never race on a shared cache line. H=2816 is also 256-byte aligned.
#include "gemma4_moe_common.h"

void main(tensor x, tensor q, tensor scales) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(x, 0);
    const int KB = H >> 7;

    #pragma loop_unroll(1)
    for (int m = start[0]; m < end[0]; ++m) {
        #pragma loop_unroll(1)
        for (int kb = 0; kb < KB; ++kb) {
            int5 xc = {kb << 7, m, 0, 0, 0};
            const bfloat128 xb = v_bf16_ld_tnsr_b(xc, x, SW_L0CS);
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
            const float64 mx = g4m_max64(v_f32_max_b(v_f32_abs_b(xf.v1), v_f32_abs_b(xf.v2)));
            const float64 sc = (mx + 1.0e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(sc));
            inv = inv * (2.0f - sc * inv);
            inv = inv * (2.0f - sc * inv);
            inv = inv * (2.0f - sc * inv);
            const minifloat256 codes = g4m_f32_pair_to_f8(xf.v1 * inv, xf.v2 * inv);
            v_f8_st_tnsr_partial(xc, q, codes, 127, 0);
            int5 scc = {kb, m, 0, 0, 0};
            v_f32_st_tnsr_partial(scc, scales, sc, 0, 0);
        }
    }
}
