// SPDX-License-Identifier: Apache-2.0
// Gemma 4 A4B deterministic top-k weighted combine.
// Tensors (dim 0 fastest): ys BF16[H,K,M], rw F32[K,M], ids I32[K,M],
// expert_scale BF16[E], routed BF16[H,M]. Index space: [ceil(H/128),M].
// routed[:,m] = bf16(sum_k rw[k,m] * expert_scale[ids[m,k]] * ys[:,k,m]).
#include "gemma4_moe_common.h"

void main(tensor ys, tensor rw, tensor ids, tensor expert_scale, tensor routed) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(ys, 1);
    const int M = get_dim_size(ys, 2);
    const int E = get_dim_size(expert_scale, 0);

    #pragma loop_unroll(1)
    for (int hb = start[0]; hb < end[0]; ++hb)
    #pragma loop_unroll(1)
    for (int m = start[1]; m < end[1]; ++m) {
        if (m >= M) continue;
        float64 a0 = 0.0f, a1 = 0.0f;
        #pragma loop_unroll(1)
        for (int k=0; k<K; ++k) {
            int5 idc={k,m,0,0,0};
            const int e=s_i32_ld_g((__global__ int*)gen_addr(idc,ids));
            if (e<0 || e>=E) continue;
            int5 rc={k,m,0,0,0};
            const float rwv=s_f32_ld_g((__global__ float*)gen_addr(rc,rw));
            int5 ec={e,0,0,0,0};
            const float esc=(float)s_bf16_ld_g((__global__ bf16*)gen_addr(ec,expert_scale));
            const float w=rwv*esc;
            int5 yc={hb<<7,k,m,0,0};
            const float64_pair_t yf=v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc,ys,SW_L0CS));
            a0=v_f32_mac_b(yf.v1,w,a0);
            a1=v_f32_mac_b(yf.v2,w,a1);
        }
        int5 oc={hb<<7,m,0,0,0};
        v_bf16_st_tnsr(oc,routed,v_convert_f32_to_bf16_all_b((float64_pair_t){a0,a1}));
    }
}
