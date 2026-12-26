// SPDX-License-Identifier: Apache-2.0
// Temporary definitive Gaudi2 float256 lane-order probe.
// x F8[256,M] contains code (row % 120); outputs are BF16[256,M].
// y0: store {v1,v2}/{v3,v4}; y1: store {v1,v3}/{v2,v4}; y2: MAC then {v1,v2}/{v3,v4}.
#include "gemma4_moe_common.h"

static inline void g4lp_store(tensor y, int m, float256 f, int swapped) {
    int5 c0={0,m,0,0,0}, c1={128,m,0,0,0};
    if (!swapped) {
        v_bf16_st_tnsr(c0,y,v_convert_f32_to_bf16_all_b((float64_pair_t){f.v1,f.v2}));
        v_bf16_st_tnsr(c1,y,v_convert_f32_to_bf16_all_b((float64_pair_t){f.v3,f.v4}));
    } else {
        v_bf16_st_tnsr(c0,y,v_convert_f32_to_bf16_all_b((float64_pair_t){f.v1,f.v3}));
        v_bf16_st_tnsr(c1,y,v_convert_f32_to_bf16_all_b((float64_pair_t){f.v2,f.v4}));
    }
}

void main(tensor x, tensor y0, tensor y1, tensor y2) {
    const int m=get_index_space_offset()[0];
    int5 xc={0,m,0,0,0};
    const minifloat256 xv=v_f8_ld_tnsr_b(xc,x,SW_L0CS);
    const float256 f=v_convert_f8_to_f32_all_b(xv);
    g4lp_store(y0,m,f,0);
    g4lp_store(y1,m,f,1);
    unsigned char one_bits=0x38;  // E4M3 1.0
    const minifloat one=*((minifloat*)&one_bits);
    float256 mac={0};
    mac=v_f8_mac_acc32_b(xv,one,mac,0);
    g4lp_store(y2,m,mac,0);
}
