// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct pad Q rows per KV head to the MME M dimension.
void main(tensor q_in, tensor q_out, int groups, int mpad)
{
    const int D = get_dim_size(q_in, 0);
    const int NH = get_dim_size(q_in, 1);
    const int KV = NH / groups;
    for (int h = 0; h < KV; ++h) {
        for (int m = 0; m < mpad; ++m) {
            for (int base = 0; base < D; base += 128) {
                int5 oc = {(h * mpad + m) * D + base, 0, 0, 0, 0};
                if (m < groups) {
                    int5 ic = {base, h * groups + m, 0, 0, 0};
                    v_bf16_st_tnsr(oc, q_out, v_bf16_ld_tnsr_b(ic, q_in));
                } else {
                    v_bf16_st_tnsr(oc, q_out, (bfloat128)0);
                }
            }
        }
    }
}
