// SPDX-License-Identifier: Apache-2.0
// Shared LUT-free math for the Gemma 4 A4B native block-FP8 MoE kernels.
#pragma once
#include "ink_math_gaudi2.h"

#define G4M_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                   SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline float64 g4m_max64(float64 x) {
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, G4M_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, G4M_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline float64 g4m_bf16r(float64 x) {
    const float64_pair_t p = {x, x};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

// PyTorch/HF gelu_pytorch_tanh: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))).
// Use the more accurate LUT-free exp/reciprocal tanh; the Pade variant can
// move values across adjacent FP8 bins after activation quantization.
static inline float64 g4m_gelu_tanh(float64 x) {
    const float64 xb = g4m_bf16r(x);
    const float64 x2 = xb * xb;
    const float64 inner = (xb + 0.044715f * x2 * xb) * 0.7978845608028654f;
    return 0.5f * xb * (1.0f + ink_tanh(inner));
}

// Convert two 64-lane F32 vectors to 128 packed FP8 E4M3 bytes.
static inline minifloat256 g4m_f32_pair_to_f8(float64 a, float64 b) {
    minifloat256 packed = 0;
    packed = v_convert_f32_to_f8_b(a, 0, SW_CLIP_FP, packed);
    packed = v_convert_f32_to_f8_b(b, 2, SW_CLIP_FP, packed);
    const minifloat256 sparse = packed;
    packed = v_f8_pack_b(sparse, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    packed = v_f8_pack_b(sparse, SW_GROUP_1 | SW_STRIDE_2, packed);
    return v_f8_mov_dual_group_pack_b(packed, SW_PACK21, (minifloat256)0);
}

static inline bfloat128 g4m_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

static inline minifloat256 g4m_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

// Quantize one 128-element activation tile. valid is 128 or 64; y1/y2 are
// 64-lane vectors. The scale remains a vector float64 because TPC-C does not
// permit a vector-to-scalar cast; callers use v_f32_st_tnsr_partial.
typedef struct {
    minifloat256 q;
    float64 scale;
} G4mQuant128;

static inline G4mQuant128 g4m_quant128(float64 y1, float64 y2, int valid) {
    G4mQuant128 r;
    const float64 mx = valid == 128 ? g4m_max64(v_f32_max_b(v_f32_abs_b(y1), v_f32_abs_b(y2)))
                                    : g4m_max64(v_f32_abs_b(y1));
    const float64 sc = (mx + 1.0e-8f) * (1.0f / 240.0f);
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(sc));
    inv = inv * (2.0f - sc * inv);
    inv = inv * (2.0f - sc * inv);
    inv = inv * (2.0f - sc * inv);
    const float64 q1 = g4m_bf16r(y1 * inv);
    if (valid == 128) {
        const float64 q2 = g4m_bf16r(y2 * inv);
        const bfloat128 qbf = v_convert_f32_to_bf16_all_b((float64_pair_t){q1,q2});
        r.q = g4m_bf16_to_f8_lo128(qbf);
    } else {
        r.q = g4m_bf16_to_f8_lo128(g4m_f32_to_bf16_lo64(q1));
    }
    r.scale = sc;
    return r;
}
