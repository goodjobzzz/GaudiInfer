// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct local-ring K/V gather to contiguous [S,D] attention buffers.
void main(tensor kcache, tensor vcache, tensor indices, tensor kout, tensor vout)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(kcache, 0);
    for (int row = start[0]; row < end[0]; ++row) {
        int5 ic = {row, 0, 0, 0, 0};
        const int src = s_i32_ld_g((__global__ int*)gen_addr(ic, indices));
        for (int base = 0; base < D; base += 128) {
            int5 sc = {base, src, 0, 0, 0};
            int5 oc = {base, row, 0, 0, 0};
            v_bf16_st_tnsr(oc, kout, v_bf16_ld_tnsr_b(sc, kcache));
            v_bf16_st_tnsr(oc, vout, v_bf16_ld_tnsr_b(sc, vcache));
        }
    }
}
