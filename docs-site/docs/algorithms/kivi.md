---
id: kivi
title: KIVI
sidebar_label: KIVI
slug: /algorithms/kivi
description: KIVI is VeloxQuant-MLX's calibration-free, deterministic reference baseline that asymmetrically quantizes keys per-channel and values per-token with a group-aligned fp16 residual window, reaching about 5.46x key compression on Apple M4.
keywords: [kivi, kv cache quantization, asymmetric quantization, 2-bit quantization, residual window, baseline]
---

# KIVI

{/* maturity:start */}
![Maturity: stable](https://img.shields.io/badge/maturity-stable-22c55e?style=flat-square) [What do these labels mean?](/docs/algorithms/overview#maturity)
{/* maturity:end */}

KIVI is VeloxQuant-MLX's re-implementation of the field's most widely-cited
KV-cache quantization baseline: ["KIVI: A Tuning-Free Asymmetric 2bit
Quantization for KV Cache"](https://arxiv.org/abs/2402.02750) (Liu, Yuan et
al., **ICML 2024**). It is included so every other algorithm in this library
can be measured against a recognized reference point.

:::info[Why a baseline?]
KIVI is not the highest-compression method here (VecInfer-2bit reaches 8×
key compression vs KIVI-2bit's ~5.8×). Its value is being **calibration-free,
deterministic, and the number reviewers expect to see compared against.**
:::

## How it works

KIVI's insight is **asymmetry** between keys and values:

1. **Keys are quantized per channel** — the quantization group runs along the
   token axis, with one `(scale, zero)` pair per channel-group. Key
   distributions have a few high-variance channels, so per-channel scales keep
   them accurate.
2. **Values are quantized per token** — the group runs along the channel axis,
   one `(scale, zero)` per token-group.
3. **fp16 residual window** — the most recent `residual_length` tokens are kept
   at full precision. Newly generated tokens dominate attention and are cheap
   to keep exact; they are quantized only once they age out of the window.
4. **Group-aligned flushes** — aged-out tokens are quantized in blocks that are
   whole multiples of `kivi_group_size`, per the paper's Algorithm 1. This is
   what makes per-channel key groups meaningful: flushing one token at a time
   would put a single element in every group, making `min == max` and the
   round-trip lossless-but-uncompressed. It also makes the result independent
   of chunking — one-shot prefill and token-by-token decode produce
   bit-identical caches.

Each group uses asymmetric min/max quantization:

```
zero  = min(group)
scale = (max(group) - min(group)) / (2**b - 1)
q     = round((group - zero) / scale)      # uint, [0, 2**b - 1]
recon = q * scale + zero
```

KIVI is **fully deterministic** — no codebook training, no rotation, no RNG —
so it adds no run-to-run variance.

## Usage

```python
import mlx_lm
from veloxquant_mlx import KVCacheConfig, KVCacheBuilder

model, tokenizer = mlx_lm.load("mlx-community/Llama-3.2-3B-Instruct-4bit")

config = KVCacheConfig(
    method="kivi",
    bit_width_inlier=2,  # KIVI default
    kivi_group_size=32,  # min/max group size
    residual_length=32,  # recent tokens kept in fp16
)
caches = KVCacheBuilder.for_model(model, config)
model.make_cache = lambda *_a, **_k: caches

response = mlx_lm.generate(model, tokenizer, prompt="...", max_tokens=120)
```

## Packed storage (opt-in)

By default the cache rounds old keys and values and writes them back as fp16,
so it **saves no memory**. Set `kivi_packed_storage=True` to store them as
bit-packed codes instead:

```python
config = KVCacheConfig(
    method="kivi",
    bit_width_inlier=4,
    kivi_packed_storage=True,
)
cache = KVCacheBuilder.for_model(model, config)
response = mlx_lm.generate(model, tokenizer, prompt="...", prompt_cache=cache)
```

The output is **bit-identical** to the default KIVI cache. Each group stores its
codes plus its minimum and maximum in the cache's own dtype, so reconstruction
is exact. A Metal kernel rebuilds the full K/V for attention on every step
(`use_metal_kernels=False` selects the pure-MLX path, which is much slower).

Measured on an Apple M4 (24 GB), 8,192-token prompt plus 64 decoded tokens,
`residual_length=128`, medians of 3 runs with each arm in its own process:

| Model, bits | Cache | Cache held | Peak above weights | Decode tok/s (min to max) |
|---|---|---|---|---|
| Llama-3.2-1B-4bit, 4 | fp16 | 277 MB | 944 MB | 41.4 (32.8 to 43.8) |
| | KIVI | 277 MB | 932 MB | 38.4 (34.3 to 41.8) |
| | KIVI packed | **88 MB** | **603 MB** | 20.8 (19.8 to 23.9) |
| Qwen3-4B-4bit, 4 | fp16 | 1246 MB | 1787 MB | 9.3 (9.0 to 10.1) |
| | KIVI | 1246 MB | 1776 MB | 8.3 (7.2 to 9.5) |
| | KIVI packed | **394 MB** | **1085 MB** | 5.1 (4.6 to 6.8) |
| Qwen3-4B-4bit, 2 | fp16 | 1246 MB | 1787 MB | 11.2 (7.8 to 11.4) |
| | KIVI | 1246 MB | 1776 MB | 12.8 (10.2 to 14.4) |
| | KIVI packed | **245 MB** | **916 MB** | 7.7 (7.1 to 15.7) |

So packed storage trades speed for memory: the cache is 3.1x to 5.1x smaller
and peak memory above the weights is 35% to 48% lower than default KIVI, while
median decode speed is roughly 40% to 46% lower. Decode timings on this machine
are noisy; see the ranges. Reproduce with
`benchmark_scripts/benchmark_kivi_packed.py` (raw results in
`figures/kivi_packed/`).

Limitations:

- Each step still expands the quantized history to a full K/V array for
  attention, so peak memory falls much less than resident cache memory.
- Not batchable: `mlx_lm.server` serves these requests one at a time.
- `kv_bits` re-quantization is not applied to this cache.
- `b` of 3, 5, 6 or 7 leaves unused bits in each 32-bit word, so it stores more
  than the estimate suggests.
- Only `method="kivi"` supports it, not `kivi_sink`.
- Not compared against mlx_lm's built-in `QuantizedKVCache`, and output quality
  is that of the default KIVI cache at the same bit width.

## Measured results

Apple M4, `max_tokens≈120`, `residual_length=32`, long-context prompt.
Source: `figures/kivi/<model>/results.json`.

| Model | KIVI-2bit key comp. | full-KV comp. | throughput vs fp16 |
|---|---|---|---|
| Llama-3.2-3B-4bit | 5.46× | 4.84× | 101% |
| Qwen2.5-7B-4bit | 5.46× | 4.85× | 101% |
| Mistral-7B-v0.3-4bit | 5.46× | 4.85× | 103% |

Full-KV compression includes the fp16 residual window, so it is not inflated.

:::note[Re-measured after #162]
All three rows were re-measured on Apple M4 after the residual-buffer fix
([#162](https://github.com/rajveer43/VeloxQuant-MLX/issues/162)). Before that
fix, decode-time keys were quantized one token at a time, which collapsed each
per-channel group to a single element and left those keys bit-exact fp16 while
still billing them as 2-bit — so the earlier numbers in this table were not
reproducible from the code.
:::

The compression ratio is **identical across all three models**, and that is
expected rather than suspicious: it is a function of `bit_width_inlier`,
`kivi_group_size`, `residual_length`, and `head_dim` — all three models have
`head_dim=128` — not of the model's identity. What differs between models is
`n_kv_heads` and `n_layers`, which scale the absolute KV bytes up and down
together and cancel in the ratio. Throughput differences (101–103%) are the
real per-model signal.

## Honest scope

:::warning[Memory, not raw speed; storage, not peak]
- KIVI's published *speedup* comes from a CUDA kernel that **does not port to
  Metal**. The default cache runs at or near fp16 throughput because the min/max
  arithmetic is cheap on a memory-bound decode path.
- Compression only manifests **once context exceeds the residual window** — at
  short prompts the whole prefill stays fp16 and the realized ratio is 1.0×
  (correct behavior, not a bug).
- **The default cache does not reduce memory**: rounded keys and values are
  written back as fp16, so the compression ratios are accounting estimates. Use
  [packed storage](#packed-storage-opt-in) for a real reduction.
- At 2 bits, raw-key reconstruction cosine on synthetic unit-norm Gaussian keys
  is ~0.93 — KIVI 2-bit is genuinely lossy, which is exactly why the fp16
  residual window exists.
:::

See `figures/kivi/fig4_vs_existing.png` for the KIVI-vs-VecInfer comparison.

See also: [NSNQuant](../algorithms/nsnquant) — the other residual-window wrapper; it differs because it adapts the data to a fixed universal codebook (NSN + Hadamard Gaussianization) rather than fitting scalar min/max scales to the data.

See also: [SKVQ](../algorithms/skvq) — the reorder+clip evolution of this same group quantizer (COLM 2024): it quantizes *both* K and V with per-token groups (the KIVI value scheme), made viable for keys by sorting channels into like-range groups, and shrinks each group's min/max window by a per-group searched clip factor. Its sliding window also quantizes decode tokens once they age out, where this wrapper's residual logic only touches the incoming block.
