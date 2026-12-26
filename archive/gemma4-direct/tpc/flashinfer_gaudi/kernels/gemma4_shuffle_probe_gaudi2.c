// SPDX-License-Identifier: Apache-2.0
// Temporary definitive v_f32_shuffle_b lane-mapping probe.
#include "gemma4_moe_common.h"

void main(tensor x, tensor out) {
    const int m = get_index_space_offset()[0];
    int5 xc = {0,m,0,0,0};
    const float64 v = v_f32_ld_tnsr_b(xc, x, SW_L0CS);
    #pragma loop_unroll(1)
    for (int oi = 0; oi < 9; ++oi) {
        const int off = oi - 4;
        #pragma loop_unroll(1)
        for (int j = 0; j < 64; ++j) {
            const uint64 mu = (uint64)(0x80u | ((j + off) & 63)) * 0x01010101u;
            const uchar256 mask = *((uchar256*)&mu);
            const float64 lane = v_f32_shuffle_b(v, mask, 0, v);
            int5 oc = {oi*64+j,m,0,0,0};
            v_f32_st_tnsr_partial(oc, out, lane, 0, 0);
        }
    }
}
