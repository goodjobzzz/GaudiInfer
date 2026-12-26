# Gemma 4 → `.g2w` Converter Design (WS2)

Converter: `deployments/gaudiinfer/source/tools/convert_gemma4.py`

Converts a Hugging Face safetensors checkpoint of **Gemma 4** (dense 31B or
MoE 26B-A4B) into a GaudiInfer `.g2w` weight pack consumed by the C++ engine
(`g2e` namespace, `WeightPack` loader).

```
python3 tools/convert_gemma4.py <model_dir> <out.g2w> [--workers N] [--limit-layers N]
```

---

## 1. Architecture

Single-pass sequential writer with lazy reads:

| Component | Role |
|---|---|
| `Ckpt` | Lazy safetensors reader. Parses each shard's JSON header once into an index `{tensor_name → (file, data_offsets, dtype, shape)}`; `read(name)` seeks and decodes only the requested tensor. Opens shard files on demand (`self.fh` cache). |
| `write_tensor(name, kind, arr)` | Appends one tensor to the output at the current write cursor, registers it in the header index, advances the cursor with 4096-byte alignment. |
| `to_fp8_143(x)` | IEEE E4M3FN value → Gaudi2 native `fp8_143` code (see §4). |
| `block_scales(w)` | Per-`[128,128]`-block amax scales, f32 (see §4). |
| `job_experts_fp8(prefix, w13, w2)` | Fused routed-expert pack: interleaved w13 (gate/up) + w2 (down), FP8 quantized with block scales (see §4). |
| `main()` | Reads `config.json`, walks the layer plan, dispatches tensors per variant, writes the container header last (see §5). |

Data flow: `HF safetensors → Ckpt.read() → (BF16 passthrough | FP8 block quant) → write_tensor() → .g2w`.

No intermediate files; memory is bounded by one tensor at a time (plus the
stacked expert arrays for a single MoE layer).

## 2. Variant handling

- **Gemma4-31B (dense)**: every layer is dense. Embedding / norms / attention
  QKV+O / gate_up+down MLP stay **exact BF16**.
- **Gemma4-26B-A4B (MoE)**: layers with `i % 2 == 1` are routed-expert layers;
  their experts are **FP8 [128,128]-block** quantized. Even layers keep BF16
  dense MLP. This single rule (`i % 2 == 1` ⇒ MoE) is the source of truth shared
  with `Gemma4Config::from_pack` parsing (risk item: pack/parse agreement).
- **Vision tower**: emitted only if `visual.patch_embed.weight` exists in the
  pack — patch embed, position embedding, per-block layer scales, and merger
  projection, all exact **BF16**.

## 3. Tensor naming conventions

Names are flat strings in the header index:

- `token_emb.weight`, `final_norm.weight`, `lm_head.weight`
- Per layer `L{i}.`: `input_layernorm.weight`, `post_attention_layernorm.weight`,
  `attn.qkv.weight`, `attn.o_proj.weight`, `mlp.gate_up_proj.weight`,
  `mlp.down_proj.weight` (dense) or
  `mlp.experts.w13.{q,s}`, `mlp.experts.w2.{q,s}`, `mlp.router.weight` (MoE)
- Vision: `visual.patch_embed.weight`, `visual.position_embedding.weight`,
  `visual.blocks.{b}.ln.weight`, `visual.merger.proj.weight`

## 4. Quantization design

### 4.1 E4M3FN → Gaudi2 fp8_143

`to_fp8_143` maps a float32 tensor to Gaudi2's native 8-bit float format:

- **Layout**: `sign(1) | exponent(4) | mantissa(3)`, **bias 7**, max value **240**
  (`0x77` = `1.875 × 2^7`), round-nearest-even, saturating.
- **Normal path** (`|x| ≥ 2^-6`): f32 bits are RNE-rounded to 3-mantissa-bit
  granularity, then `code = (exp - 127 + 7) << 3 | man`, clipped to `[0, 0x77]`.
- **Subnormal path** (`|x| < 2^-6`): `code = rint(|x| × 512)` (step `2^-9`).
- Sign bit OR-ed in; saturation caps at `0x77` so no overflow to NaN codes.

### 4.2 Block scales

`block_scales(w)` computes, per `[128,128]` tile, the amax of the tile as an
f32 scale (`max(amax, 1e-8)` to avoid log-0). Tiles pad with zeros when the
tensor is not a multiple of 128. Scales are stored as separate `f32` tensors
with the `.s` suffix, shaped `[rows/128, cols/128]` per expert.

### 4.3 Fused expert packing (`job_experts_fp8`)

Mirrors `convert_qwen4_moe.py` so the shared C++ expert kernels are reused:

- `w13.q` `[E, H, 2F]`: gate column `2i` and up column `2i+1` interleaved
  (`0::2` / `1::2`); `w13.s` `[E, H/128, 2F/128]` scales aligned with the
  interleaved columns (`max(gate_scales, up_scales)` per block).
- `w2.q` `[E, F, H]`, `w2.s` `[E, F/128, H/128]`: down projection, natural layout.
- Per expert `e`: `g = w13[e, :, :F]` (gate), `u = w13[e, :, F:]` (up),
  `d = w2[e]` (down).

Dtype codes in the header: `"bf16"` (exact, 2 bytes), `"f32"` (scales),
`"f8"` (quantized, 1 byte).

## 5. `.g2w` container format specification

```
Offset  Size        Field
0       8           Magic: ASCII "G2EW0001"
8       8           u64 LE: JSON header length in bytes
16      var         JSON header (UTF-8), zero-padded to DATA_START
4 MiB   var         Tensor data region, each tensor 4096-byte aligned
```

- **`DATA_START = 4 MiB`** (`4 << 20`): the header region is reserved; the JSON
  header must fit in `DATA_START - 16` bytes (checked at write time).
- **`ALIGN = 4096`**: every tensor starts at a 4096-byte boundary; padding bytes
  between tensors are zero-filled. This lets the C++ loader map/align tensors
  without memcpy.
- **JSON header fields**:
  - `format`: `"g2e-weights-1"`
  - `model`: source model directory basename
  - `layers`: number of decoder layers written (`--limit-layers` aware)
  - `config`: the `text_config` (or top-level) dict from `config.json`
  - `has_vision`: bool, set when `visual.patch_embed.weight` present
  - `data_start`, `data_bytes`: region metadata
  - `tensors`: ordered list of `{name, dtype, shape}`; data position is
    implicit (sequential, 4096-aligned) — the loader walks the list in order.

## 6. Validation & error handling

- Header size checked against `DATA_START` before writing.
- `Ckpt.read` raises `KeyError` on unknown tensor names (fail-fast on layout
  mismatch between converter and config).
- `--limit-layers` allows truncating the layer walk for smoke tests; the header
  records the actual `layers` count so the engine parses consistently.

## 7. Extension points

- Parallel conversion (`--workers`) is stubbed via `ProcessPoolExecutor` in the
  reference layout; per-tensor jobs are pure functions of checkpoint tensors.
- Additional variants (e.g. vision-only packs) can reuse `write_tensor` + the
  same header schema by appending tensors and updating `layers`/`config`.