// SPDX-License-Identifier: Apache-2.0
// Gemma4 Direct PV context compaction.
// Physical input BF16 [D, Mpad*KV] is the MME PV output; only the first G
// rows per KV head are valid. Output BF16 [D, KV*G] stores logical heads
// contiguously as [heads,D]. SRF 0: G; SRF 1: Mpad. KV=dim1/Mpad.
// D must be a multiple of 128.
void main(tensor ctx, tensor out, int G, int mpad) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(ctx, 0);
    for (int h = start[1]; h < end[1]; ++h) {
        for (int tile = start[0]; tile < end[0]; ++tile) {
            const int base = tile << 7;
            if (base >= D) continue;
            for (int r = 0; r < G; ++r) {
                int5 sc = {base, (h * mpad + r) * D, 0, 0, 0};
                int5 oc = {base, (h * G + r) * D, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_bf16_ld_tnsr_b(sc, ctx));
            }
        }
    }
}
