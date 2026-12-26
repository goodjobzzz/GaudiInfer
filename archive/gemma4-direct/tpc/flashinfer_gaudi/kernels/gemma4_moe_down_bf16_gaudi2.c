// SPDX-License-Identifier: Apache-2.0
// Gemma 4 A4B native top-k down projection with BF16 activations.
// Weights are packed_h_n_padded FP8; y is the BF16 output of up_bf16.
// No activation quantization or act_sc is used.
#include "gemma4_moe_common.h"

void main(tensor y, tensor ids, tensor wq, tensor ws, tensor ys) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KP = get_dim_size(wq, 1);  // 768
    const int E = get_dim_size(wq, 2);
    const int KB = KP >> 7;             // 6

    #pragma loop_unroll(1)
    for (int grp = start[0]; grp < end[0]; ++grp)
    #pragma loop_unroll(1)
    for (int k = start[1]; k < end[1]; ++k)
    #pragma loop_unroll(1)
    for (int m = start[2]; m < end[2]; ++m) {
        int5 idc = {k, m, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(idc, ids));
        if (e < 0 || e >= E) continue;
        const int n0 = grp << 8;
        const int sg0 = n0 >> 7;
        float128 a0 = {0}, a1 = {0};

        #pragma loop_unroll(1)
        for (int kb = 0; kb < KB; ++kb) {
            int5 sc0={sg0,kb,e,0,0}, sc1={sg0+1,kb,e,0,0};
            const float ws0=s_f32_ld_g((__global__ float*)gen_addr(sc0,ws));
            const float ws1=s_f32_ld_g((__global__ float*)gen_addr(sc1,ws));
            const float64 s0=(float64)ws0, s1=(float64)ws1;
            float128 b0={0}, b1={0};
            #pragma loop_unroll(1)
            for (int kk = 0; kk < 128; ++kk) {
                const int kj = kb*128 + kk;
                int5 wc={n0,kj,e,0,0};
                const bfloat128_pair_t wp = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(wc,wq,SW_L0CS));
                int5 yc={kj,k,m,0,0};
                const bf16 act = s_bf16_ld_g((__global__ bf16*)gen_addr(yc,y));
                b0=v_bf16_mac_acc32_b(wp.v1,act,b0,0);
                b1=v_bf16_mac_acc32_b(wp.v2,act,b1,0);
            }
            // wp.v1/wp.v2 are the first/second logical 128 rows; each
            // float128 contains the first/second 64 rows of that block.
            a0.v1=v_f32_mac_b(b0.v1,s0,a0.v1); a0.v2=v_f32_mac_b(b0.v2,s0,a0.v2);
            a1.v1=v_f32_mac_b(b1.v1,s1,a1.v1); a1.v2=v_f32_mac_b(b1.v2,s1,a1.v2);
        }
        int5 oc={n0,k,m,0,0};
        v_bf16_st_tnsr(oc,ys,v_convert_f32_to_bf16_all_b((float64_pair_t){a0.v1,a0.v2}));
        oc[0]=n0+128;
        v_bf16_st_tnsr(oc,ys,v_convert_f32_to_bf16_all_b((float64_pair_t){a1.v1,a1.v2}));
    }
}
