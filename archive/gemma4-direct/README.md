# GaudiInfer Gemma4 Direct experiment archive

Archived on 2026-12-13 at the user's request.

This directory contains the paused `Gemma4Direct` experiment: native DirectRuntime T=1 code, Gemma-specific TPC kernels, captured MME descriptors, author-layout experimental packs, and migration notes.

It is **not** the production serving path. The stable engine is the original native GraphBuilder + official Gemma 4 Assistant MTP implementation. `G2E_GEMMA4_DIRECT` support and Direct-only kernels were removed from the active source/build after archiving.

Contents:

- `src/gemma4_direct.cpp`, `include/g2e/gemma4_direct.hpp`: paused Direct engine.
- `tpc/flashinfer_gaudi/kernels/`: Gemma kernel sources, including stable and experimental variants.
- `tools/mme_descs_gemma4/`: 142 captured MME descriptors for dense/attention shapes.
- `tools/ink_direct_tool.cpp`, `tools/capture_gemma4_mme.sh`: descriptor capture tooling with Gemma specs.
- `packs/`: experimental author-layout 31B/A4B and L1 packs.
- `docs/gemma4-direct-migration.md`: design, fixes, A/B results and reasons for pausing.

Stable runtime packs remain outside this archive at `/mnt/480g/gemma-4-*.g2w`.
