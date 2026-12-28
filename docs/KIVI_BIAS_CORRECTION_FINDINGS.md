# KIVI Attention-Score Bias Correction Findings (#1059)

Empirical evaluation of Tuncer et al. (2026), *"Quantized Keys Steal Attention: Bias Correction for KV-Cache Compression in Video Diffusion"* ([arXiv:2605.26266](https://arxiv.org/abs/2605.26266)), adapted to low-bit KIVI KV caches in LLM inference on Apple Silicon (MLX).

## Method Summary

Under uniform round-to-nearest (RTN) dithering $\epsilon_c \sim \mathcal{U}(-\Delta_c/2, +\Delta_c/2)$, softmax exponentiation introduces a positive Jensen bias into each quantized key's attention logit:

$$B^{\text{exact}}_{q,i} = \sum_{c=1}^{D} \log\!\left(\frac{\sinh(\alpha_{q,i,c})}{\alpha_{q,i,c}}\right), \qquad \alpha_{q,i,c} = \frac{s \, |q_c| \, \Delta_{i,c}}{2}$$

and its 2nd-order Taylor approximation:

$$B^{\text{taylor}}_{q,i} = \frac{s^2}{24} \sum_{c=1}^{D} q_c^2 \, \Delta_{i,c}^2.$$

Subtracting $B_{q,i}$ before softmax restores $\mathbb{E}[\exp(\hat{\ell}_i - B_{q,i})] = \exp(\ell_i)$.

**Implementation details:**
- **Group factorization:** Because KIVI quantizes keys per channel over token groups of size $g$ (`kivi_group_size=32`), $\Delta_{m,c}$ is constant across all $g$ tokens in group $m$. Both modes evaluate bias over $G = N_{\text{quantized}} / g$ groups (32× fewer entries than $S_{kv}$) and broadcast across the group, setting exact `0.0` on the fp16 residual tail.
- **Overflow-free exact mode:** `KIVIKVCache._exact_log_sinhc` uses the 6th-order series $\alpha^2/6 - \alpha^4/180 + \alpha^6/2835$ for $\alpha < 0.1$ and the overflow-free identity $\alpha + \operatorname{log1p}(-e^{-2\alpha}) - \log(2\alpha)$ for $\alpha \ge 0.1$, chunked across `S_q` (16 queries per chunk) to bound prefill scratch memory.
- **Zero extra storage on packed KIVI:** `KIVIKVCache` retains `_k_scales` (`[B, H_kv, G, D]`, float32) only when `kivi_bias_correction=True`; `KIVIPackedKVCache` derives $\Delta$ directly from its already-stored `_k_min` and `_k_max`.
- **Disabled by default:** When `kivi_bias_correction=False`, no scales are stored, `attention_bias()` returns `None`, and outputs are bit-identical to plain KIVI.

## Hardware & Protocol

- **Hardware:** Apple M5 Pro, 24 GB unified memory, macOS 26.5.1, Python 3.12.16, MLX 0.33.0, `mlx-lm` 0.32.2.
- **Reproducible script:** [`benchmark_scripts/benchmark_kivi_bias_correction.py`](../benchmark_scripts/benchmark_kivi_bias_correction.py)
- **Committed raw results:**
  - [`figures/kivi_bias_correction/qwen3-4b-4bit/results.json`](../figures/kivi_bias_correction/qwen3-4b-4bit/results.json)
  - [`figures/kivi_bias_correction/llama-3.2-3b-instruct-4bit/results.json`](../figures/kivi_bias_correction/llama-3.2-3b-instruct-4bit/results.json)
- **Quality protocol:** Paired teacher-forced next-token NLL over `768` continuation tokens (`256` tokens × 3 repository documents: `README.md`, `CHANGELOG.md`, `CITATIONS.md`) following a `1,024`-token chunked prefill (`kivi_group_size=32`, `residual_length=128`), evaluated at both INT2 and INT4 against FP16. 95% confidence intervals are paired bootstrap CIs (`2,000` resamples, seed `42`).
- **Performance protocol:** Isolated subprocesses per arm in alternating order across `3` repeats (`prompt=2,048` tokens in 512-token chunks, `64` decode tokens, INT2). Memory metrics report **MLX active cache memory** (`held_mb`, above model weights) and **MLX peak memory** (`peak_mb`, above model weights).

## Quality Results (Paired Teacher-Forced NLL)

### `mlx-community/Qwen3-4B-4bit` (QK-Norm architecture)

| Bits | Arm | Mean NLL | PPL | ΔNLL vs FP16 (95% CI) | ΔNLL vs KIVI (95% CI) | Mean KL vs FP16 | Top-1 vs FP16 |
|---:|---|---:|---:|---|---|---:|---:|
| FP16 | `fp16` | 2.5363 | 12.632 | +0.0000 | — | 0.0000 | 100.0% |
| **INT2** | `kivi` | 2.6101 | 13.601 | +0.0738 [+0.0301, +0.1169] | — | 0.1348 | 84.5% |
| **INT2** | `kivi_bias_taylor` | 2.6433 | 14.059 | +0.1070 [+0.0547, +0.1602] | +0.0332 [−0.0189, +0.0872] | 0.1554 | 82.7% |
| **INT2** | **`kivi_bias_exact`** | **2.5914** | **13.349** | **+0.0551 [+0.0148, +0.0965]** | **−0.0187 [−0.0646, +0.0266]** | **0.1214** | **84.9%** |
| **INT4** | `kivi` | 2.5412 | 12.696 | +0.0050 [−0.0027, +0.0129] | — | 0.0037 | 95.4% |
| **INT4** | `kivi_bias_taylor` | 2.5408 | 12.690 | +0.0045 [−0.0030, +0.0119] | −0.0005 [−0.0094, +0.0085] | 0.0034 | 96.5% |
| **INT4** | **`kivi_bias_exact`** | **2.5363** | **12.633** | **+0.0001 [−0.0077, +0.0079]** | **−0.0049 [−0.0126, +0.0033]** | **0.0034** | 95.3% |

### `mlx-community/Llama-3.2-3B-Instruct-4bit` (no QK-Norm)

| Bits | Arm | Mean NLL | PPL | ΔNLL vs FP16 (95% CI) | ΔNLL vs KIVI (95% CI) | Mean KL vs FP16 | Top-1 vs FP16 |
|---:|---|---:|---:|---|---|---:|---:|
| FP16 | `fp16` | 3.0712 | 21.569 | +0.0000 | — | 0.0000 | 100.0% |
| **INT2** | **`kivi`** | **3.3014** | **27.150** | **+0.2301 [+0.1687, +0.2926]** | — | **0.2415** | **77.2%** |
| **INT2** | `kivi_bias_taylor` | 3.3321 | 27.997 | +0.2609 [+0.2027, +0.3201] | +0.0307 [−0.0077, +0.0700] | 0.2581 | 76.4% |
| **INT2** | `kivi_bias_exact` | 3.3379 | 28.160 | +0.2666 [+0.2019, +0.3390] | +0.0365 [−0.0037, +0.0816] | 0.2672 | 74.2% |
| **INT4** | `kivi` | 3.0769 | 21.692 | +0.0057 [−0.0017, +0.0133] | — | 0.0044 | 97.0% |
| **INT4** | `kivi_bias_taylor` | 3.0745 | 21.639 | +0.0033 [−0.0043, +0.0110] | −0.0024 [−0.0081, +0.0030] | 0.0044 | 97.0% |
| **INT4** | `kivi_bias_exact` | 3.0786 | 21.728 | +0.0073 [−0.0003, +0.0149] | +0.0017 [−0.0047, +0.0072] | 0.0045 | 97.3% |

## Throughput & Memory Overhead (INT2, prompt=2,048, decode=64, Apple M5 Pro 24 GB)

| Model | Arm | Cache held MB | Peak above weights MB | Prefill tok/s | Decode tok/s (min–max) |
|---|---|---:|---:|---:|---:|
| **Qwen3-4B-4bit** | `fp16` | 339.8 | 1,053.2 | 1,737.2 | 63.8 (60.4–68.0) |
| | `kivi` | 339.8 | 1,133.9 | 1,752.6 | 54.3 (48.7–64.6) |
| | `kivi_bias_taylor` | 349.4 (+2.8%) | 1,599.0 | 1,241.7 (0.71×) | 57.3 (49.5–59.0) |
| | `kivi_bias_exact` | 349.4 (+2.8%) | 2,323.1 | 204.5 (0.12×) | 38.7 (37.2–42.7, 0.71×) |
| **Llama-3.2-3B-4bit** | `fp16` | 264.3 | 892.6 | 2,481.7 | 66.9 (65.9–67.6) |
| | `kivi` | 264.3 | 1,061.4 | 2,482.1 | 64.2 (61.4–65.8) |
| | `kivi_bias_taylor` | 271.6 (+2.8%) | 1,443.3 | 1,105.2 (0.45×) | 41.2 (35.5–49.8, 0.64×) |
| | `kivi_bias_exact` | 271.6 (+2.8%) | 2,017.2 | 244.4 (0.10×) | 29.6 (20.9–30.3, 0.46×) |

## Analysis & Takeaways

1. **Taylor overcorrects at INT2 — exact CGF is required when bias correction helps.** Because $\log(\sinh(\alpha)/\alpha) \le \alpha^2/6$ with growing gap at large $\alpha$, `kivi_bias_taylor` regressed INT2 NLL on Qwen3-4B (`+0.0332` nats vs baseline KIVI) while `kivi_bias_exact` reduced the INT2 gap to FP16 by **25%** (`+0.0738 -> +0.0551` nats), cut KL divergence by **10%** (`0.1348 -> 0.1214`), and brought INT4 NLL to within `0.0001` nats of FP16 (`2.5363` vs `2.5363`). (Paired 95% CIs vs KIVI still cross zero at `n=768`, so this is a directional improvement rather than the dramatic INT2-beats-INT4 jump observed in video diffusion.)
2. **Model architecture matters: QK-Norm vs non-QK-Norm.** Qwen3-4B applies RMSNorm to queries and keys before RoPE (QK-Norm), keeping key channel magnitudes bounded so KIVI's per-channel uniform quantization noise better matches the uniform-dither assumption. Llama-3.2-3B lacks QK-Norm and exhibits large channel and BOS attention-sink outliers; a single outlier in a 32-token group stretches $\Delta = (\max - \min) / 3$ far beyond the typical token spacing, causing both Taylor (`+0.0307`) and exact (`+0.0365`) corrections to over-penalize quantized keys.
3. **Dense additive masks carry measurable SDPA overhead.** Retained `_k_scales` add only `+2.8%` to active cache memory (`+7.3` to `+9.6` MB at 2,048 tokens; `0 B` extra on `KIVIPackedKVCache`), but passing a materialized `[B, H_q, S_q, S_kv]` additive mask into `mx.fast.scaled_dot_product_attention` reduces prefill throughput (`0.45–0.71×` for Taylor; `0.10–0.12×` for exact) and increases peak transient memory (`+382` to `+465` MB for Taylor, `+956` to `+1,189` MB for exact during 512-token prefill chunks).
4. **Recommendation:** Keep `kivi_bias_correction=False` by default. For quality-sensitive INT2/INT4 evaluation on QK-Norm architectures (such as Qwen3), `kivi_bias_correction=True` with `kivi_bias_correction_mode="exact"` is the recommended setting; do not expect gains on non-QK-Norm models without first isolating attention sinks or channel outliers.
