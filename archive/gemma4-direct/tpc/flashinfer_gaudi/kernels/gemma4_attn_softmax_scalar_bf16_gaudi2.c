// SPDX-License-Identifier: Apache-2.0
// Scalar correctness baseline for one padded attention row. Tensors are
// flattened so row strides never depend on DirectTpcTensor rank handling.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

void main(tensor scores, tensor probs, int valid, float scale, int G, int valid_suffix,
          int mpad, int row, int head, int S)
{
    const int row_base = (head * mpad + row) * S;
    const int lo = valid_suffix ? S - valid : 0;
    const int hi = valid_suffix ? S : valid;
    float mx = -1.0e30f;
    for (int s = 0; s < S; ++s) {
        int5 c = {row_base + s, 0, 0, 0, 0};
        const float f = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(c, scores)) * scale;
        if (s >= lo && s < hi && f > mx) mx = f;
    }
    float64 sum = 0.0f;
    for (int s = 0; s < S; ++s) {
        int5 c = {row_base + s, 0, 0, 0, 0};
        const float f = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(c, scores)) * scale;
        float64 p = 0.0f;
        if (s >= lo && s < hi) p = ink_exp((float64)(f - mx));
        sum += p;
        v_bf16_st_tnsr_partial(c, probs, v_convert_f32_to_bf16_all_b((float64_pair_t){p,p}), 0, 0);
    }
    const float64 inv = ink_recip(sum);
    for (int s = 0; s < S; ++s) {
        int5 c = {row_base + s, 0, 0, 0, 0};
        const float p = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(c, probs));
        const float64 v = (float64)p * inv;
        v_bf16_st_tnsr_partial(c, probs, v_convert_f32_to_bf16_all_b((float64_pair_t){v,v}), 0, 0);
    }
    (void)G;
}
