// SPDX-License-Identifier: Apache-2.0
// Gemma 4 A4B native top-k block-FP8 gate/up + GELU, BF16 activation output.
// Same packed_h_n_padded accumulation as the FP8 up kernel, but no activation
// quantization. The engine quantizes y with the existing block-quant op.
#include "gemma4_moe_common.h"

static inline minifloat g4ub_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

void main(tensor xq, tensor xs, tensor ids, tensor wq, tensor ws, tensor y) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(wq, 1);
    const int FP = get_dim_size(wq, 0) >> 1;
    const int E = get_dim_size(wq, 2);
    const int KB = H >> 7;
    const int UP_BLOCKS = FP >> 7;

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
        const int u0 = FP + n0;
        const int sg0 = n0 >> 7;
        const int su0 = UP_BLOCKS + sg0;
        float256 a = {0}, b = {0};

        #pragma loop_unroll(1)
        for (int kb = 0; kb < KB; ++kb) {
            int5 scg0={sg0,kb,e,0,0}, scg1={sg0+1,kb,e,0,0};
            int5 scu0={su0,kb,e,0,0}, scu1={su0+1,kb,e,0,0};
            const float sg_a=s_f32_ld_g((__global__ float*)gen_addr(scg0,ws));
            const float sg_b=s_f32_ld_g((__global__ float*)gen_addr(scg1,ws));
            const float su_a=s_f32_ld_g((__global__ float*)gen_addr(scu0,ws));
            const float su_b=s_f32_ld_g((__global__ float*)gen_addr(scu1,ws));
            int5 xsc={kb,m,0,0,0};
            const float xscale=s_f32_ld_g((__global__ float*)gen_addr(xsc,xs));
            const float64 sga=(float64)(sg_a*xscale), sgb=(float64)(sg_b*xscale);
            const float64 sua=(float64)(su_a*xscale), sub=(float64)(su_b*xscale);
            float256 b0={0}, c0={0};
            #pragma loop_unroll(1)
            for (int kk = 0; kk < 128; kk += 4) {
                int5 xc={kb*128+kk,m,0,0,0};
                const unsigned int p=s_u32_ld_g((__global__ unsigned int*)gen_addr(xc,xq));
                #pragma loop_unroll(1)
                for (int j = 0; j < 4; ++j) {
                    const int kj = kb*128 + kk + j;
                    const minifloat x = g4ub_b2f8(p >> (j << 3));
                    int5 wc={n0,kj,e,0,0};
                    int5 uc={u0,kj,e,0,0};
                    b0=v_f8_mac_acc32_b(v_f8_ld_tnsr_b(wc,wq,SW_L0CS),x,b0,0);
                    c0=v_f8_mac_acc32_b(v_f8_ld_tnsr_b(uc,wq,SW_L0CS),x,c0,0);
                }
            }
            a.v1=v_f32_mac_b(b0.v1,sga,a.v1); a.v3=v_f32_mac_b(b0.v3,sga,a.v3);
            a.v2=v_f32_mac_b(b0.v2,sgb,a.v2); a.v4=v_f32_mac_b(b0.v4,sgb,a.v4);
            b.v1=v_f32_mac_b(c0.v1,sua,b.v1); b.v3=v_f32_mac_b(c0.v3,sua,b.v3);
            b.v2=v_f32_mac_b(c0.v2,sub,b.v2); b.v4=v_f32_mac_b(c0.v4,sub,b.v4);
        }

        const float64 y00=g4m_gelu_tanh(a.v1)*g4m_bf16r(b.v1);
        const float64 y01=g4m_gelu_tanh(a.v3)*g4m_bf16r(b.v3);
        int5 yc={n0,k,m,0,0};
        v_bf16_st_tnsr(yc,y,v_convert_f32_to_bf16_all_b((float64_pair_t){y00,y01}));
        yc[0]=n0+128;
        const float64 y10=g4m_gelu_tanh(a.v2)*g4m_bf16r(b.v2);
        const float64 y11=g4m_gelu_tanh(a.v4)*g4m_bf16r(b.v4);
        v_bf16_st_tnsr(yc,y,v_convert_f32_to_bf16_all_b((float64_pair_t){y10,y11}));
    }
}
