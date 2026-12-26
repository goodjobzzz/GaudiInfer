// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct write one new K/V row per head into a head-major cache.
void main(tensor knew, tensor vnew, tensor kc, tensor vc, int row)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(knew, 0);
    for (int h = start[0]; h < end[0]; ++h) {
        for (int base = 0; base < D; base += 128) {
            int5 sc = {base, h, 0, 0, 0};
            int5 dc = {base, row, h, 0, 0};
            v_bf16_st_tnsr(dc, kc, v_bf16_ld_tnsr_b(sc, knew));
            v_bf16_st_tnsr(dc, vc, v_bf16_ld_tnsr_b(sc, vnew));
        }
    }
}
