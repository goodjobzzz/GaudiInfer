// SPDX-License-Identifier: Apache-2.0
// F32-accumulating FP8 MME epilogue: out = bf16(y_f32 * x_scale * w_scale).
// Scalar lane order is the correctness baseline; w_scale is natural F32.
void main(tensor y, tensor x_scale, tensor w_scale, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(y, 0);
    const int begin = start[0] << 7;
    const int finish = end[0] << 7;
    for (int m = start[1]; m < end[1]; ++m) {
        int5 xc = {0, m, 0, 0, 0};
        const float xs = s_f32_ld_g((__global__ float*)gen_addr(xc, x_scale));
        for (int i = begin; i < finish && i < N; ++i) {
            int5 yc = {i, m, 0, 0, 0}, wc = {i, 0, 0, 0, 0};
            const float v = s_f32_ld_g((__global__ float*)gen_addr(yc, y)) * xs *
                            s_f32_ld_g((__global__ float*)gen_addr(wc, w_scale));
            const float64 bf = (float64)v;
            v_bf16_st_tnsr_partial(yc, out, v_convert_f32_to_bf16_all_b((float64_pair_t){bf,bf}), 0, 0);
        }
    }
}
