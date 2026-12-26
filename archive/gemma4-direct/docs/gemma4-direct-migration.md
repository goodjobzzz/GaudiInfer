# Gemma 4 migration to the GaudiInfer author's Direct engine

Date: 2026-12-13 (Asia/Shanghai)

## Why the previous optimization was not the author route

The initial Gemma 4 implementation reused the author's `GraphBuilder`/Synapse recipe substrate but not the author's Qwen execution architecture. It added local manual attention, fixed-capacity zero-row KV gathers, block-FP8 graph dequantization, `packed_h_n_padded` MoE TPC kernels, and a static GraphBuilder Assistant-MTP loop. Those paths are useful correctness fallbacks, but they are not the GaudiInfer author's high-performance Qwen4/Qwen3.5 route.

The authoritative author implementation is [`JChen-318/GaudiInfer`](https://github.com/JChen-318/GaudiInfer), especially:

- `include/g2e/direct_mme.hpp`, `src/direct_mme.cpp`: DirectRuntime/DirectPlan, SCAL dispatch, SOB/monitor chains, PDMA patching, `run_chain`/`run_waves`.
- `include/g2e/direct_attn.hpp`, `src/direct_attn.cpp`: MME + 24-TPC + 48 MiB SRAM flash decoding.
- `include/g2e/qwen4_moe_direct.hpp`, `src/qwen4_moe_direct.cpp`, `src/qwen4_moe_dprefill.cpp`: FP8 dense bank, native MoE, Rolling-SRAM active-expert grouped GEMM, cached Direct plans.
- `src/qwen35.cpp`: SDPA/FP8 chunked prefill and Direct B1/B8/tree verification.
- `include/g2e/prefix_cache.hpp`, `src/prefix_cache.cpp`: host pinned/disk KV snapshot architecture.

Qwen-specific QSA indexer, GDN, Hyper-Connections, PLE, SwiGLU and DFlash2 model semantics are **not** Gemma features and are not being copied.

## Migration milestones

### M1: dense 31B Direct T=1 + SDPA prefill

- Add `Gemma4Direct` using the author's DirectRuntime/DirectPlan/MmeTemplate/Fp8Weight organization.
- Consume row-scale FP8 `.w/.s[N]` weights; build natural/BF16/interleaved scale banks.
- Capture new Gemma MME descriptors with the author's `ink_direct_tool capture` method; `tools/capture_gemma4_mme.sh` automates the dense and attention shape set. Synapse 1.24 resets GCFG during `synInitialize`, so the tool calls the public `synConfigurationSet` API after Device acquisition and before compilation. Capture must also run with `LOG_LEVEL_MME_STACK=0`; the default logger level otherwise makes `MmeLogger::printMmeDescriptor` return without writing files.
- Use separate Q/K/V/O projections initially; do not invent a fused QKV layout before the Direct path is validated.
- Use `sdpa_recomp_fwd_bf16` for rows > 1; keep the manual graph path behind `G2E_GEMMA4_MANUAL_ATTN=1` and `G2E_GEMMA4_PREFILL_SDPA=0`.
- Add Gemma variants of the author's direct norm/quant and activation kernels:
  - direct RMSNorm weight (no Qwen `1+w` assumption),
  - GELU-tanh and SiLU modes,
  - safe `F=21504` tile handling.
- Gate Direct activation on SCAL, descriptors, kernels and geometry; otherwise fall back to Synapse explicitly.
- Reproduce the author's Synapse TPC/MME anchor before the first Direct launch. `DirectRuntime` construction alone only warms NOP/SOB state; without a Synapse TPC launch the first Direct kernel can page-fault.

### M2: A4B author expert layout and Direct MoE

- New `pack_version=5` author layout: `fp8_b128_ekn_gu2`.
- Gate/up are independently zero-padded from F=704 to F=768, block-128 quantized, then stored with adjacent gate/up columns.
- Down is `[E,768,H]` with the author's H/256 permutation.
- Header records `transpose_after_quantization=true` and `layout_transform=gu2_adjacent_columns_h256`.
- Reuse the author's DirectDynMmeSet, active-expert histogram, LPT balancing, SRAM dequantization and MME||TPC overlap.
- A4B dense F=2112 is not a multiple of 128; the M2 GELU/quant path must add a safe tail before enabling Direct for A4B. M1's F=21504 path is tile-aligned.
- Keep the existing native top-k MoE as the correctness fallback until logits/argmax and quality A/B pass.

### M3: heterogeneous Direct attention and verify

- Generalize the author's DirectAttn geometry for Gemma local KV=16/8, G=2, D=256, window=1024 and full KV=4/2, G=8, D=512.
- Attention scale is `1.0`; full K=V uses raw K projection followed by unscaled V norm.
- Capture D512 QK/PV descriptors and ring-aware local descriptors.
- Preserve read-only target verify plus accepted-prefix commit.

### M4: MTP, batching and prefix cache

- Keep the official four-layer Q-only Assistant semantics and shared target KV.
- Move draft/verify to cached Direct plans; add TopK64/rejection sampling for sampled requests.
- Add B=8 batched verify/commit and actual-running-batch adaptive K.
- Add host-RAM KV snapshot/prefix restore using the author's cache design.

## Validation gates

- Direct T=1 logits/argmax against the existing graph path on the same pack.
- SDPA prefill and Direct decode text/vision parity.
- A4B v5 expert q/s byte mapping and dequant reference.
- Ring wrap, heterogeneous head dims, full/local masks and K=V behavior.
- Sampling rejection distribution and greedy near-tie accounting.
- Same-pack, same-prompt, same-output pure/spec effective tok/s and HBM workspace.
- Existing 59 host tests, static audit and real-pack byte-exact checks remain green.

## M1 numerical, fallback and performance notes

Direct M1 is intentionally not bit-identical to the Synapse graph path:

- FP8 MME produces raw BF16 and a TPC epilogue applies activation/row-weight scales; the graph uses the fused FP8 GEMM epilogue.
- RMSNorm/quant uses LUT-free TPC math with BF16-rounded inverse scales.
- Q/K RoPE consumes F32 tables; V is unscaled RMSNorm. GELU uses the LUT-free `gelu_pytorch_tanh` implementation.
- Attention uses the author-style LUT-free exponential and normalized BF16 probabilities before PV.
- Final softcap uses LUT-free tanh before partial argmax.

Acceptance therefore compares logits/argmax, greedy quality and repeat determinism rather than requiring bit-exact equality. Systematic argmax divergence or quality regression blocks default-on promotion.

Direct is opt-in via `G2E_GEMMA4_DIRECT=1`. Initialization, request-time plan-build and warmup failures safely fall back to Synapse and record `direct_failed()`/`direct_failure_reason()`/`direct_fallback_count()`. A failure after `run_chain` starts is not converted to fallback because target KV may already contain the new row; the request fails and resets. `G2E_GEMMA4_BF16_HEAD=1` explicitly disables Direct M1.

Initialization reproduces the production `Qwen4MoeDirect::finish_init` caller contract: after constructing DirectRuntime and before the first Direct TPC/MME, it launches and synchronizes one tiny Synapse `head_recipe(1, argmax)` as a hardware anchor. It does not rely on `ensure_token_embedding()` or precompile having run previously.

Descriptor initialization validates `tools/mme_descs_gemma4/manifest.json` schema, M/K/N, operand dtypes, transpose mode, non-empty descriptors and MME completion signals. Missing/mismatched descriptors select Synapse.

Performance counters are exposed through `Gemma4` and `/stats`:

- `direct_plan_build_count()`, `direct_plan_clear_count()`, `direct_lazy_plan_build_count()`
- `direct_plan_count()`, `direct_fallback_count()`

Known M1 costs, not optimized yet: slot switches clear cache-address-bound plans and rebuild on the next decode; crossing a full-attention bucket boundary lazily builds that bucket during a request; startup warmup builds only the active bucket. Local K/V gather is one combined TPC stage per KV head (16 stages) to stay below the SCAL monitor-pool limit.

## M2 host skeleton status

- `Gemma4Config` accepts and validates the v5 `fp8_b128_ekn_gu2` contract, including Fpad768, adjacent-GU columns, H256 down permutation, block scales and `transpose_after_quantization=true`.
- `Gemma4Direct` has an A4B geometry guard, per-layer expert weight bank, shared-dense + routed MoE stage skeleton, and tail-safe FP8 rescale for F=2112.
- The stage skeleton uses `gemma4_moe_up_gu2_bf16_gaudi2`, `gemma4_router_topk_bf16_gaudi2` and the existing down/combine kernels. The up/router kernels pass CPU reference checks; A4B MME descriptors and device validation are still pending, so `direct_moe_ready()` remains false and initialization falls back safely.
- The v5 graph MoE fallback is explicitly rejected as pending rather than interpreting the author layout as natural/v4 weights. Existing v4 `packed_h_n_padded` native MoE is unchanged.
- Real v5 A4B and 31B pack headers parse successfully on the host; v4 padded A4B config regression also passes.

## Current status

- M1 Direct T=1, SDPA prefill, Direct stats getters and Gemma direct-kernel variants are implemented and build on the host. Direct is opt-in via `G2E_GEMMA4_DIRECT=1` until device A/B passes.
- The author's `ink_direct_tool tpctest` passes with `SCAL_CONFIG_FILE_PATH=tools/scal-g2e-direct.json` (100% bit-identical). The new direct-dq device test stages 0–3 complete without a device fault after adding the author's Synapse TPC anchor. Its remaining numerical mismatches were traced primarily to incorrect test-reference scale deinterleaving and BF16 rounding order, not a kernel fault.
- M1 static review found and fixed the known P0 issues: separate full Q/O widths, qdim-sized attention output quantization, SOB/monitor accounting, completion signaling, DMA races, scale stores, unscaled V norm, slot plan invalidation, token-range checks, KV gather physical-dimension selection, RoPE 128-element stepping, partial FP8 tail stores and scalar loads.
- M2 author-layout converter and v5 validator are implemented; small synthetic/limit-layer packs pass, 59 host tests are green, static audit reports 0 errors/0 warnings, and the dedicated server builds successfully.
- M2 Direct MoE host skeleton is implemented: v5 GU2 expert banks, shared dense plus routed branches, router/top-k, `up_gu2`/down/combine, F2112 tail-safe rescale and old-v4 fallback. CPU references pass; `direct_moe_ready` remains false until A4B descriptors and device A/B.
- The full 31B author-layout pack is written and verified: `/mnt/qnapshare/gaudiinfer/models/g2w/gemma-4-31b-author.g2w` (29.147 GiB, 1617 tensors, SHA-256 `30c0e5b377a4b5ac3b79e2bdf244ced6c00e3a21fecc103d413742f01d121379`).
- The full A4B author-layout pack is written and verified on NVMe: `/home/wwczzz/gaudi2-models-nvme/gemma4/gemma-4-a4b-author.g2w` (25.981 GiB, 1387 tensors, SHA-256 `c7ed37cf4d591dbbbf5965b5a2448126490fe2d408de6b597b326fe58bcc055c`). Both packs passed built-in verify, independent scan and checkpoint comparison.
- M1 Direct accepts the existing vision pack for text T=1 while vision prefill remains on Synapse, so no separate text-only pack is required.
- Descriptor export is solved: Synapse 1.24 defaults the `MME_STACK` logger to level 6, and `MmeLogger::printMmeDescriptor` early-returns unless that logger is enabled. Running capture with `LOG_LEVEL_MME_STACK=0` produces the expected `act_*_mme_descriptor_dump_*.txt` files. All 36 Gemma shapes (142 descriptors) are captured; Q, full-O, down, local-QK and full-QK `gemmtest` checks are 100% bit-identical.
- The first end-to-end M1 A/B failed correctness. Layer tracing isolated and fixed residual handling, scalar RoPE, M128-padded QK/PV, flattened attention buffers, scalar softmax/softcap, and MLP layout issues. The latest L1 author-pack trace matches the graph at layer 0 (`max_abs=0.5`, `mean_abs=0.013`) and both paths return argmax token 497; logits max/mean difference is 8.56/0.47.
- **Production decision (2026-12-13):** the Direct branch is paused. It became a second custom kernel effort rather than a faithful reuse of the author's mature Qwen path, and full-31B numerical drift remained. `G2E_GEMMA4_DIRECT` defaults off; the stable native GraphBuilder + official Assistant MTP engine is restored. No new Direct kernels or device experiments are part of the current optimization route.
