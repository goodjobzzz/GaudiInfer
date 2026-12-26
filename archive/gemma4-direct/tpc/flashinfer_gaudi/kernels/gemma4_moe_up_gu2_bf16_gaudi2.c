// SPDX-License-Identifier: Apache-2.0
// Gemma4 A4B author-layout block-FP8 up projection.
// Physical ABI (dim 0 fastest):
//   xq  F8  [H,M]       xs F32 [H/128,M]
//   ids I32 [K,M]       wq F8  [1536,H,E]   ws F32 [12,H/128,E]
//   y   BF16 [768,K,M]
// wq columns are row-interleaved GU: col 2*i = gate_i, col 2*i+1 = up_i.
// Each 256-column load therefore contains 128 logical outputs; float256
// components v1/v2 are even/odd gate/up for the first 64 outputs and v3/v4
// are even/odd gate/up for the second 64. Scale rows 2*b/2*b+1 are gate/up
// for logical 128-output block b. Block 5 has 64 valid + 64 zero outputs.
#include "gemma4_moe_common.h"

static inline minifloat g4ug_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline bfloat128 g4m_interleave_2x64(float64 even, float64 odd) {
    const uchar256 lid = read_lane_id_1b_b();
    const uchar256 l8 = lid & (uchar256)7u;
    const uchar256 src = (((lid & (uchar256)8u) >> 3) << 2);
    const uchar256 sh = (uchar256)0x80u | src | (l8 & (uchar256)3u);
    const float64 er = v_f32_shuffle_b(even, sh, 0, even);
    const float64 or_ = v_f32_shuffle_b(odd, sh, 0, odd);
    const float64 lo = v_f32_sel_less_i32_b((int64)l8, (int64)4, er, or_);

    float64 even_hi = 0, odd_hi = 0;
    even_hi = v_f32_mov_dual_group_b(even, 0xffffffff, 4, 0, MkWr(1, 1), even_hi);
    even_hi = v_f32_mov_dual_group_b(even, 0xffffffff, 5, 1, MkWr(1, 1), even_hi);
    even_hi = v_f32_mov_dual_group_b(even, 0xffffffff, 6, 2, MkWr(1, 1), even_hi);
    even_hi = v_f32_mov_dual_group_b(even, 0xffffffff, 7, 3, MkWr(1, 1), even_hi);
    odd_hi = v_f32_mov_dual_group_b(odd, 0xffffffff, 4, 0, MkWr(1, 1), odd_hi);
    odd_hi = v_f32_mov_dual_group_b(odd, 0xffffffff, 5, 1, MkWr(1, 1), odd_hi);
    odd_hi = v_f32_mov_dual_group_b(odd, 0xffffffff, 6, 2, MkWr(1, 1), odd_hi);
    odd_hi = v_f32_mov_dual_group_b(odd, 0xffffffff, 7, 3, MkWr(1, 1), odd_hi);
    const float64 erh = v_f32_shuffle_b(even_hi, sh, 0, even_hi);
    const float64 orh = v_f32_shuffle_b(odd_hi, sh, 0, odd_hi);
    const float64 hi = v_f32_sel_less_i32_b((int64)l8, (int64)4, erh, orh);
    return v_convert_f32_to_bf16_all_b((float64_pair_t){lo, hi});
}

void main(tensor xq, tensor xs, tensor ids, tensor wq, tensor ws, tensor y) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(xq, 0);
    const int HB = H >> 7;
    const int E = get_dim_size(wq, 2);

    for (int k = start[1]; k < end[1]; ++k) {
        for (int m = start[2]; m < end[2]; ++m) {
            int5 idc = {k, m, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(idc, ids));
            if (e < 0 || e >= E) continue;
            for (int b = start[0]; b < end[0]; ++b) {
                const int n0 = b << 8;
                float64 ge = 0, go = 0, ue = 0, uo = 0;
                for (int kb = 0; kb < HB; ++kb) {
                    int5 xsc = {kb, m, 0, 0, 0};
                    int5 scg = {b << 1, kb, e, 0, 0};
                    int5 scu = {(b << 1) + 1, kb, e, 0, 0};
                    const float xscale = s_f32_ld_g((__global__ float*)gen_addr(xsc, xs));
                    const float sg = s_f32_ld_g((__global__ float*)gen_addr(scg, ws)) * xscale;
                    const float su = s_f32_ld_g((__global__ float*)gen_addr(scu, ws)) * xscale;
                    int5 xc = {kb << 7, m, 0, 0, 0};
                    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, xq);
                    const unsigned int p = s_u32_ld_g(xp);
                    const minifloat x0 = g4ug_b2f8(p), x1 = g4ug_b2f8(p >> 8);
                    const minifloat x2 = g4ug_b2f8(p >> 16), x3 = g4ug_b2f8(p >> 24);
                    float256 dot = {0};
                    for (int kk = 0; kk < 128; kk += 4) {
                        int5 wc = {n0, (kb << 7) + kk, e, 0, 0};
                        const minifloat256 w = v_f8_ld_tnsr_b(wc, wq, SW_L0CS);
                        dot = v_f8_mac_acc32_b(w, x0, dot, 0);
                        dot = v_f8_mac_acc32_b(w, x1, dot, 0);
                        dot = v_f8_mac_acc32_b(w, x2, dot, 0);
                        dot = v_f8_mac_acc32_b(w, x3, dot, 0);
                    }
                    ge += dot.v1 * (float64)sg; ue += dot.v2 * (float64)su;
                    go += dot.v3 * (float64)sg; uo += dot.v4 * (float64)su;
                }
                float64 ye = g4m_gelu_tanh(ge) * g4m_bf16r(ue);
                float64 yo = g4m_gelu_tanh(go) * g4m_bf16r(uo);
                if (b == 5) {
                    const uint64 lid = read_lane_id_4b_b();
                    ye = v_f32_sel_less_i32_b((int64)lid, (int64)32, ye, (float64)0);
                    yo = v_f32_sel_less_i32_b((int64)lid, (int64)32, yo, (float64)0);
                }
                int5 yc = {b << 7, k, m, 0, 0};
                v_bf16_st_tnsr(yc, y, g4m_interleave_2x64(ye, yo));
            }
        }
    }
}
