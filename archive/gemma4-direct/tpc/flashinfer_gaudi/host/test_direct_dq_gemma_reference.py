#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU semantic reference for the Gemma direct-dq author-kernel variants."""
import math
import struct
from array import array


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def bf16(x):
    u = struct.unpack("<I", struct.pack("<f", f32(x)))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u))[0]


def fp8(x):
    # Test values stay in the normal finite E4M3 range; nearest-even search is slow but unambiguous.
    x = f32(x)
    sign = 0x80 if math.copysign(1.0, x) < 0 else 0
    a = abs(x)
    best, err = 0, float("inf")
    for code in range(0x78):
        e, m = (code >> 3) & 15, code & 7
        v = math.ldexp(m / 8.0, 1 - 7) if e == 0 else math.ldexp(1.0 + m / 8.0, e - 7)
        d = abs(v - a)
        if d < err or (d == err and not (code & 1)):
            best, err = code, d
    return sign | best


def quant_row(values):
    scale = bf16(bf16(max(abs(v) for v in values) + 1.0e-8) * bf16(1.0 / 240.0))
    inv = bf16(1.0 / scale)
    return [fp8(bf16(v * inv)) for v in values], scale


def norm_reference(raw, residual, swb, sa, weight, mode):
    h = len(raw)
    summed = [bf16(bf16(raw[i] * bf16(swb[i] * sa)) + residual[i]) for i in range(h)]
    mean = f32(sum(f32(v * v) for v in summed) / h)
    rrms = f32(1.0 / math.sqrt(mean + 1.0e-6))
    normalized = [bf16(summed[i] * bf16(weight[i] + (1.0 if mode == 0 else 0.0)) * rrms) for i in range(h)]
    return quant_row(normalized)


def activate(x, mode):
    if mode == 0:
        return x
    if mode == 1:
        return bf16(0.5 * x * (1.0 + math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))))
    return bf16(x / (1.0 + math.exp(-x)))


def mul_reference(gate, up, swb, sa, mode):
    values = [bf16(activate(gate[i], mode) * bf16(up[i] * bf16(swb[i] * sa))) for i in range(len(gate))]
    return quant_row(values)


def main():
    # All three widths exercise the non-multiple-of-four 128-element tail:
    # 256 -> 2 tiles, 2816 -> 22 tiles, 5376 -> 42 tiles.
    for h in (256, 2816, 5376):
        assert (h // 128) % 4 == 2
        for r in (1, 2):
            for row in range(r):
                raw = [f32(((i * 17 + row * 3) % 31) - 15) / 8 for i in range(h)]
                residual = [f32(((i * 7 + row * 5) % 13) - 6) / 16 for i in range(h)]
                swb = [f32(1 + ((i * 3) % 5)) / 64 for i in range(h)]
                weight = [f32(((i * 11 + row) % 17) - 8) / 16 for i in range(h)]
                sa = 0.125 * (row + 1)
                q0, s0 = norm_reference(raw, residual, swb, sa, weight, 0)
                q1, s1 = norm_reference(raw, residual, swb, sa, weight, 1)
                assert q0 != q1, "norm modes should differ when raw weights are used"
                # Mode 1 must match a direct-weight RMSNorm with no hidden +1.
                summed = [bf16(bf16(raw[i] * bf16(swb[i] * sa)) + residual[i]) for i in range(h)]
                rrms = f32(1.0 / math.sqrt(f32(sum(f32(v * v) for v in summed) / h) + 1.0e-6))
                direct = [bf16(summed[i] * bf16(weight[i]) * rrms) for i in range(h)]
                qd, sd = quant_row(direct)
                assert q1 == qd and s1 == sd

    # Exercise the former activated[136] boundary and the new F=21504 capacity.
    f = 21504
    gate = [f32(((i * 13) % 23) - 11) / 8 for i in range(f)]
    up = [f32(((i * 19) % 29) - 14) / 16 for i in range(f)]
    swb = [f32(1 + ((i * 5) % 7)) / 128 for i in range(f)]
    qg, sg = mul_reference(gate, up, swb, 0.5, 1)
    qs, ss = mul_reference(gate, up, swb, 0.5, 2)
    q0, s0 = mul_reference([activate(g, 2) for g in gate], up, swb, 0.5, 0)
    assert qg[-1] != 0 and qs[-1] != 0, "last tile must be exercised"
    assert q0 == qs and s0 == ss, "raw SiLU mode must match legacy pre-activated input"
    assert qg != qs, "GELU and SiLU modes must differ"
    print(f"PASS direct-dq Gemma semantics: H=256/2816/5376, R=1/2, F={f}, norm modes, GELU/SiLU, last tile")


if __name__ == "__main__":
    main()
