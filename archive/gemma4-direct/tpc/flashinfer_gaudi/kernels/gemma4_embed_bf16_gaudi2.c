// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct token embedding gather from [vocab, hidden] BF16.
void main(tensor table, tensor ids, tensor output, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 ic = {0, 0, 0, 0, 0};
    const int tok = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
    for (int grp = start[0]; grp < end[0]; ++grp) {
        int5 c = {grp << 7, 0, 0, 0, 0};
        int5 tc = {grp << 7, tok, 0, 0, 0};
        const float64_pair_t x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, table));
        v_bf16_st_tnsr(c, output, v_convert_f32_to_bf16_all_b((float64_pair_t){x.v1 * scale, x.v2 * scale}));
    }
}
