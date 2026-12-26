# Gemma-4 archive provenance

Recovered 2026-12-26 from `/mnt/480g/gaudiinfer-direct` (archived 2026-12-13),
plus the converter design doc from `~/gaudi2/docs/design/`.

Covers both Gemma-4 variants in one engine:

- Gemma-4-31B (dense, hidden 5376 / intermediate 21504)
- Gemma-4-26B-A4B (MoE)

`src/gemma4_direct.cpp` discriminates the two (`dense31` / `a4b`).

Note: this is the paused Direct (M1/M2) experiment, not the stable native
GraphBuilder/Synapse serving path. The stable path's source files
(`src/gemma4.cpp`, `apps/server/backend_gemma4.cpp`,
`apps/g2e_gemma4_server.cpp`, `tools/convert_gemma4.py`) were not found in
any commit, stash or backup of this clone; only their build objects and
`g2e_gemma4_server` remain in `deployments/gaudiinfer/build/` (2026-12-13..19).
