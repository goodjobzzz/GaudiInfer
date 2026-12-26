// SPDX-License-Identifier: Apache-2.0
// Gemma 4 A4B native top-k block-FP8 down projection.
// Tensors (dim 0 fastest; converter expert_layout=packed_h_n_padded):
//   aq F8[768,K,M], as F32[6,K,M], ids I32[K,M]
//   wq F8[H,768,E], ws F32[ceil(H/128),6,E], ys BF16[H,K,M].
// Index space: [ceil(H/256),K,M]. No scalar parameters.
// K is zero-padded from 704 to 768. Every 256 output rows are packed as
// [0,128,1,129,...], so {v1,v3} is the first logical 128 and {v2,v4} the second.
#include "gemma4_moe_common.h"

static inline minifloat g4d_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

#define G4D_SUB4(W0,W1,W2,W3,P,DO_W) do { \
    if (DO_W) { wc0[1]+=4; wc1[1]+=4; wc2[1]+=4; wc3[1]+=4; } \
    const minifloat x0=g4d_b2f8((P)), x1=g4d_b2f8((P)>>8), x2=g4d_b2f8((P)>>16), x3=g4d_b2f8((P)>>24); \
    b0=v_f8_mac_acc32_b((W0),x0,b0,0); if (DO_W) (W0)=v_f8_ld_tnsr_b(wc0,wq,SW_L0CS); \
    b0=v_f8_mac_acc32_b((W1),x1,b0,0); if (DO_W) (W1)=v_f8_ld_tnsr_b(wc1,wq,SW_L0CS); \
    b0=v_f8_mac_acc32_b((W2),x2,b0,0); if (DO_W) (W2)=v_f8_ld_tnsr_b(wc2,wq,SW_L0CS); \
    b0=v_f8_mac_acc32_b((W3),x3,b0,0); if (DO_W) (W3)=v_f8_ld_tnsr_b(wc3,wq,SW_L0CS); \
} while (0)

void main(tensor aq, tensor as, tensor ids, tensor wq, tensor ws, tensor ys) {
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
        int5 wc0={n0,0,e,0,0}, wc1={n0,1,e,0,0}, wc2={n0,2,e,0,0}, wc3={n0,3,e,0,0};
        minifloat256 w0=v_f8_ld_tnsr_b(wc0,wq,SW_L0CS), w1=v_f8_ld_tnsr_b(wc1,wq,SW_L0CS);
        minifloat256 w2=v_f8_ld_tnsr_b(wc2,wq,SW_L0CS), w3=v_f8_ld_tnsr_b(wc3,wq,SW_L0CS);
        float256 a = {0};

        #pragma loop_unroll(1)
        for (int kb=0; kb<KB; ++kb) {
            int5 sc0={sg0,kb,e,0,0}, sc1={sg0+1,kb,e,0,0};
            const float ws0=s_f32_ld_g((__global__ float*)gen_addr(sc0,ws));
            const float ws1=s_f32_ld_g((__global__ float*)gen_addr(sc1,ws));
            int5 asc={kb,k,m,0,0};
            const float avs=s_f32_ld_g((__global__ float*)gen_addr(asc,as));
            const float64 s0=(float64)(ws0*avs), s1=(float64)(ws1*avs);
            int5 xc={kb<<7,k,m,0,0};
            __global__ unsigned int* xp=(__global__ unsigned int*)gen_addr(xc,aq);
            unsigned int pa0=s_u32_ld_g_inc(&xp), pa1=s_u32_ld_g_inc(&xp);
            unsigned int pa2=s_u32_ld_g_inc(&xp), pa3=s_u32_ld_g_inc(&xp);
            float256 b0={0};
            #pragma loop_unroll(1)
            for (int s=0; s<7; ++s) {
                G4D_SUB4(w0,w1,w2,w3,pa0,1); pa0=s_u32_ld_g_inc(&xp);
                G4D_SUB4(w0,w1,w2,w3,pa1,1); pa1=s_u32_ld_g_inc(&xp);
                G4D_SUB4(w0,w1,w2,w3,pa2,1); pa2=s_u32_ld_g_inc(&xp);
                G4D_SUB4(w0,w1,w2,w3,pa3,1); pa3=s_u32_ld_g_inc(&xp);
            }
            const int last=(kb==KB-1);
            G4D_SUB4(w0,w1,w2,w3,pa0,!last); if (!last) pa0=s_u32_ld_g_inc(&xp);
            G4D_SUB4(w0,w1,w2,w3,pa1,!last); if (!last) pa1=s_u32_ld_g_inc(&xp);
            G4D_SUB4(w0,w1,w2,w3,pa2,!last); if (!last) pa2=s_u32_ld_g_inc(&xp);
            G4D_SUB4(w0,w1,w2,w3,pa3,!last); if (!last) pa3=s_u32_ld_g_inc(&xp);
            a.v1=v_f32_mac_b(b0.v1,s0,a.v1); a.v3=v_f32_mac_b(b0.v3,s0,a.v3);
            a.v2=v_f32_mac_b(b0.v2,s1,a.v2); a.v4=v_f32_mac_b(b0.v4,s1,a.v4);
        }
        int5 oc={n0,k,m,0,0};
        v_bf16_st_tnsr(oc,ys,v_convert_f32_to_bf16_all_b((float64_pair_t){a.v1,a.v3}));
        oc[0]=n0+128;
        v_bf16_st_tnsr(oc,ys,v_convert_f32_to_bf16_all_b((float64_pair_t){a.v2,a.v4}));
    }
}
