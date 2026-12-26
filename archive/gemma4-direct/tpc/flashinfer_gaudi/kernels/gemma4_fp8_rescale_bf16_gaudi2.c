// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct FP8 MME epilogue with a safe partial final 128-column tile.
// out[n,m] = bf16(y[n,m] * (x_scale[m] * w_scale[n])); w_scale is
// DirectRuntime::interleave_f32_scales() order.
void main(tensor y, tensor x_scale, tensor w_scale, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(y, 0);
    for (int m = start[1]; m < end[1]; ++m) {
        int5 xc = {0, m, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_scale));
        for (int c = start[0]; c < end[0]; ++c) {
            const int col = c << 7;
            const int valid = N - col < 128 ? N - col : 128;
            if (valid <= 0) continue;
            int5 yc = {col, m, 0, 0, 0};
            int5 w0c = {col, 0, 0, 0, 0}, w1c = {col + 64, 0, 0, 0, 0};
            const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y));
            const float64 w0 = v_f32_ld_tnsr_b(w0c, w_scale);
            const float64 w1 = v_f32_ld_tnsr_b(w1c, w_scale);
            float64_pair_t out;
            out.v1 = yf.v1 * (w0 * xs);
            out.v2 = yf.v2 * (w1 * xs);
            v_bf16_st_tnsr_partial(yc, output, v_convert_f32_to_bf16_all_b(out), valid - 1, 0);
        }
    }
}
