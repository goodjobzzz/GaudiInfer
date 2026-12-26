// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct elementwise BF16 add with a safe partial tail.
void main(tensor a, tensor b, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(a, 0);
    for (int grp = start[0]; grp < end[0]; ++grp) {
        const int base = grp << 7;
        if (base >= N) continue;
        int5 c = {base, 0, 0, 0, 0};
        const bfloat128 av = v_bf16_ld_tnsr_b(c, a);
        const bfloat128 bv = v_bf16_ld_tnsr_b(c, b);
        const bfloat128 out = av + bv;
        if (N - base < 128) v_bf16_st_tnsr_partial(c, output, out, N - base - 1, 0);
        else v_bf16_st_tnsr(c, output, out);
    }
}
