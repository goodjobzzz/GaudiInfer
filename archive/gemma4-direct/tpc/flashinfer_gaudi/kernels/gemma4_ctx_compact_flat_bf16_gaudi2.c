// SPDX-License-Identifier: Apache-2.0
// Compact padded PV heads using flattened tensors.
void main(tensor ctx, tensor out, int G, int mpad, int D, int KV)
{
    for (int h = 0; h < KV; ++h) {
        for (int g = 0; g < G; ++g) {
            for (int base = 0; base < D; base += 128) {
                int5 ic = {(h * mpad + g) * D + base, 0, 0, 0, 0};
                int5 oc = {(h * G + g) * D + base, 0, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_bf16_ld_tnsr_b(ic, ctx));
            }
        }
    }
}
