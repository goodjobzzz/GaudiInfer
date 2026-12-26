// SPDX-License-Identifier: Apache-2.0
// Gemma4 128-expert softmax router, top-8 with deterministic low-id ties.
// Adapted from the author ink_route_gaudi2 pick chain: BF16 logits are
// converted to F32, all 128 softmax terms are evaluated, the eight largest
// logits are selected (ties -> lower expert id), and their softmax weights
// are renormalized over the selected set.
// Tensors (dim 0 fastest): logits BF16 [128,M], ids I32 [8,M], weights F32 [8,M].
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64 g4r_min64(float64 x) {
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2,
        SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, x));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1,
        SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, x));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    float64 r = v_f32_shuffle_b(x, (uchar256)0x80, 0, x);
    #pragma loop_unroll(7)
    for (int lane = 1; lane < 8; ++lane)
        r = v_f32_min_b(r, v_f32_shuffle_b(x, (uchar256)(0x80 | lane), 0, x));
    return r;
}

static inline float64 g4r_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2,
        SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1,
        SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    float64 r = v_f32_shuffle_b(x, (uchar256)0x80, 0, x);
    #pragma loop_unroll(7)
    for (int lane = 1; lane < 8; ++lane)
        r = v_f32_max_b(r, v_f32_shuffle_b(x, (uchar256)(0x80 | lane), 0, x));
    return r;
}

void main(tensor logits, tensor ids, tensor weights) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 i0 = v_convert_i32_to_f32_b(lane << 1, 0);
    const float64 i1 = i0 + 1.0f;
    for (int m = start[0]; m < end[0]; ++m) {
        int5 lc = {0, m, 0, 0, 0};
        const bfloat128 lb = v_bf16_ld_tnsr_b(lc, logits);
        const float64_pair_t lf = v_convert_bf16_to_f32_all_b(lb);
        float64 v0 = lf.v1, v1 = lf.v2;
        const float64 mx = v_f32_max_b(g4r_max64(v0), g4r_max64(v1));
        const float64 s0 = ink_exp(v0 - mx), s1 = ink_exp(v1 - mx);
        float64 out_e = 0, out_w = 0;
        for (int k = 0; k < 8; ++k) {
            const float64 best = v_f32_max_b(g4r_max64(v0), g4r_max64(v1));
            const float64 c0 = v_f32_sel_eq_f32_b(v0, best, i0, 1.0e9f);
            const float64 c1 = v_f32_sel_eq_f32_b(v1, best, i1, 1.0e9f);
            const float64 e = v_f32_min_b(g4r_min64(c0), g4r_min64(c1));
            const float64 h0 = v_f32_sel_eq_f32_b(i0, e, s0, 0.0f);
            const float64 h1 = v_f32_sel_eq_f32_b(i1, e, s1, 0.0f);
            const float64 sv = row_sum(h0 + h1);
            out_e = v_f32_sel_eq_f32_b(i0, (float)k, e, out_e);
            out_w = v_f32_sel_eq_f32_b(i0, (float)k, sv, out_w);
            v0 = v_f32_sel_eq_f32_b(i0, e, -1.0e30f, v0);
            v1 = v_f32_sel_eq_f32_b(i1, e, -1.0e30f, v1);
        }
        const float64 wsum = row_sum(v_f32_sel_less_f32_b(i0, 8.0f, out_w, 0.0f)) + 1.0e-20f;
        const float64 wn = out_w * ink_recip(wsum);
        int5 oc = {0, m, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, weights, wn, 7, 0);
        v_i32_st_tnsr_partial(oc, ids, v_convert_f32_to_i32_b(out_e, SW_RHNE), 7, 0);
    }
}
