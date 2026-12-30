"""Uniform vs. adaptive KV precision benchmark (issue #256).

Answers issue #256's research question directly: does gating KV-cache
precision by token *age* beat a uniform, budget-matched baseline?

Compares three configurations on real Apple Silicon inference:

  fp16-baseline    every token, every layer, 16-bit (no compression)
  uniform-int4     every token quantized to a single fixed bit-width
                    (KVCacheConfig(method="kivi", bit_width_inlier=4) —
                    KIVI at a fixed bit-width *is* "uniform INT4": no
                    residual-window special-casing beyond the KIVI default,
                    same shared min/max group quantizer AgeTieredKV uses)
  age-tiered       recent tokens at 8-bit, mid-age at 4-bit, old at 2-bit
                    (KVCacheConfig(method="age_tiered"), this repo's own
                    method — see docs-site/docs/algorithms/age-tiered.md)

For each configuration, measures:
  * perplexity            — causal-LM next-token perplexity, computed WITH
                             the configuration's cache wired into the
                             forward pass (unlike this file's sibling
                             model_kv_benchmark.py's compute_perplexity*,
                             which never touches a cache at all — that
                             measures the model, not the cache).
  * generation quality     — output text is saved for manual inspection;
                             no automatic scoring (perplexity is the
                             quantitative signal here, matching how every
                             other perplexity-based benchmark in this repo
                             is reported).
  * peak memory            — mx.get_peak_memory(), reset between configs.
  * latency / throughput   — real generate() timing, never assumed.
  * key reconstruction error — mean squared error between the
    quantized cache's returned keys and the fp16 baseline keys at
    matched positions, averaged over layers. Not measured anywhere else in
    this repo; this is the metric issue #256 explicitly asks for and no
    existing benchmark script reports.

The configurations are not necessarily budget matched. Compare their estimated
full-KV storage ratios before interpreting quality or speed differences.

Usage::

    PYTHONPATH=. python benchmark_scripts/benchmark_age_tiered.py \\
        --model mlx-community/Llama-3.2-3B-Instruct-4bit
"""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import platform
import sys
import time
from pathlib import Path

if __package__:
    from .result_format import (
        collect_tokens,
        estimated_full_kv_ratio,
        estimated_split_kv_ratios,
        metrics,
        new_run,
        prompt_hash,
        write_results,
    )
else:
    from result_format import (
        collect_tokens,
        estimated_full_kv_ratio,
        estimated_split_kv_ratios,
        metrics,
        new_run,
        prompt_hash,
        write_results,
    )

import mlx.core as mx
import numpy as np

# A long-context prompt so age-tiering actually has old tokens to act on —
# AgeTieredKV's default age_mid_boundary is 1024, so the prefill needs to
# clear that by a comfortable margin (same rationale as benchmark_kivi.py's
# PROMPT: KIVI-family methods only show their effect once context exceeds
# their residual/boundary window).
_PASSAGE = (
    "The key-value cache stores the attention keys and values of every past "
    "token so the model need not recompute them. Its size grows linearly with "
    "context length and, on Apple Silicon unified memory, it competes with the "
    "model weights and the operating system for the same pool. Not every "
    "token in that cache is equally important to future predictions: recently "
    "generated tokens dominate attention scores, while tokens far in the past "
    "contribute comparatively little to any single next-token decision. "
)
PROMPT = (_PASSAGE * 60) + (
    "\n\nGiven the passage above, explain why recent tokens might tolerate "
    "less precision loss than older tokens, and why a uniform bit-width "
    "might not be the most efficient way to compress a KV cache."
)


def _ensure_path() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _peak_mib() -> float:
    get_peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return float(get_peak()) / (1024**2)


def _reset_peak() -> None:
    reset_peak = getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory
    reset_peak()


def _hardware() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine()}
    try:
        import subprocess

        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        mem = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        if chip:
            info["chip"] = chip
        if mem:
            info["ram_gib"] = round(int(mem) / (1024**3), 1)
    except Exception:
        pass
    return info


def _layers_and_head_dim(model):
    layers = getattr(model, "layers", None) or model.model.layers
    args = getattr(model, "args", None) or model.model.args
    first_attn = None
    for L in layers:
        attn = getattr(L, "self_attn", None) or getattr(L, "attn", None)
        if attn is not None:
            first_attn = attn
            break
    head_dim = getattr(first_attn, "head_dim", None) or (
        args.hidden_size // args.num_attention_heads
    )
    return layers, head_dim


def _build_fp16_caches(model) -> list:
    from mlx_lm.models.cache import KVCache as _FallbackCache

    layers, _ = _layers_and_head_dim(model)
    return [_FallbackCache() for _ in layers]


def _build_kivi_uniform_caches(model, bits: int, group_size: int) -> list:
    from mlx_lm.models.cache import KVCache as _FallbackCache

    from veloxquant_mlx import KVCacheConfig
    from veloxquant_mlx.cache.kivi_cache import KIVIKVCache

    layers, head_dim = _layers_and_head_dim(model)
    caches = []
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if attn is None:
            caches.append(_FallbackCache())
            continue
        hd = getattr(attn, "head_dim", None) or head_dim
        cfg = KVCacheConfig(
            method="kivi",
            head_dim=hd,
            bit_width_inlier=bits,
            kivi_group_size=group_size,
            # A large residual window so "uniform" really means uniform
            # over the measured prompt, not accidentally age-gated by
            # KIVI's own fp16 residual — this comparison is uniform-INT4
            # vs. age-tiered, not KIVI-vs-age-tiered.
            residual_length=1,
            seed=42 + i,
        )
        caches.append(KIVIKVCache(cfg))
    return caches


def _build_age_tiered_caches(
    model,
    age_recent_boundary: int,
    age_mid_boundary: int,
    bits_recent: int,
    bits_mid: int,
    bits_old: int,
    group_size: int,
) -> list:
    from mlx_lm.models.cache import KVCache as _FallbackCache

    from veloxquant_mlx import KVCacheConfig
    from veloxquant_mlx.cache.age_tiered_cache import AgeTieredKVCache

    layers, head_dim = _layers_and_head_dim(model)
    caches = []
    for layer in layers:
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if attn is None:
            caches.append(_FallbackCache())
            continue
        hd = getattr(attn, "head_dim", None) or head_dim
        cfg = KVCacheConfig(
            method="age_tiered",
            head_dim=hd,
            age_recent_boundary=age_recent_boundary,
            age_mid_boundary=age_mid_boundary,
            age_bits_recent=bits_recent,
            age_bits_mid=bits_mid,
            age_bits_old=bits_old,
            age_group_size=group_size,
        )
        caches.append(AgeTieredKVCache(cfg))
    return caches


def _generate(model, tokenizer, prompt: str, max_tokens: int, caches: list) -> tuple:
    from mlx_lm.generate import generate_step

    prompt_ids = tokenizer.encode(prompt)
    eos_ids = set(getattr(tokenizer, "eos_token_ids", ()) or ())
    t0 = time.perf_counter()
    generated = collect_tokens(
        generate_step(mx.array(prompt_ids), model, max_tokens=max_tokens, prompt_cache=caches),
        eos_ids,
    )
    elapsed = time.perf_counter() - t0
    return tokenizer.decode(generated), len(generated), elapsed


def _cache_aware_perplexity(model, tokenizer, text: str, caches: list, max_tokens: int) -> float:
    """Next-token perplexity computed WITH the given prompt_cache wired into
    the forward pass, so the cache's compression actually participates in
    the measurement (unlike model_kv_benchmark.py's compute_perplexity*,
    which never passes a cache at all).
    """
    tokens = tokenizer.encode(text)[:max_tokens]
    if len(tokens) < 4:
        return float("nan")

    input_ids = mx.array(tokens[:-1], dtype=mx.int32)[None]
    targets = tokens[1:]

    logits = model(input_ids, cache=caches)
    if isinstance(logits, tuple):
        logits = logits[0]
    mx.eval(logits)
    logits_np = np.array(logits[0], dtype=np.float32)

    total_nll = 0.0
    for t, tgt in enumerate(targets):
        lg = logits_np[t]
        lg_shifted = lg - lg.max()
        log_sum_exp = np.log(np.sum(np.exp(lg_shifted)))
        log_prob_tgt = lg_shifted[tgt] - log_sum_exp
        total_nll -= log_prob_tgt
    try:
        return math.exp(total_nll / len(targets))
    except OverflowError:
        return float("inf")


def _reconstruction_error(model, tokenizer, text: str, build_caches_fn, max_tokens: int) -> float:
    """Mean-squared error between a compressed cache's returned keys (after
    quantize-then-dequantize) and the fp16 baseline's keys, at the same
    positions, averaged across layers. This is the "attention reconstruction
    error" issue #256 asks for and no other benchmark in this repo measures.
    """
    tokens = tokenizer.encode(text)[:max_tokens]
    if len(tokens) < 4:
        return float("nan")
    input_ids = mx.array(tokens[:-1], dtype=mx.int32)[None]

    fp16_caches = _build_fp16_caches(model)
    _ = model(input_ids, cache=fp16_caches)
    mx.eval([c.keys for c in fp16_caches if getattr(c, "keys", None) is not None])

    test_caches = build_caches_fn()
    _ = model(input_ids, cache=test_caches)
    mx.eval([getattr(c, "keys", None) for c in test_caches])

    errs = []
    for fp16_c, test_c in zip(fp16_caches, test_caches, strict=True):
        fp16_k = getattr(fp16_c, "keys", None)
        test_k = getattr(test_c, "keys", None)
        if fp16_k is None or test_k is None:
            continue
        fp16_k32 = fp16_k.astype(mx.float32)
        test_k32 = test_k.astype(mx.float32)
        n = min(
            getattr(fp16_c, "offset", 0),
            getattr(test_c, "offset", 0),
            fp16_k32.shape[2],
            test_k32.shape[2],
        )
        if n == 0:
            continue
        mse = mx.mean((fp16_k32[:, :, :n] - test_k32[:, :, :n]) ** 2)
        errs.append(float(mse.item()))

    return float(np.mean(errs)) if errs else float("nan")


def _run_config(
    model,
    tokenizer,
    name: str,
    build_caches_fn,
    max_tokens: int,
    ppl_tokens: int,
) -> dict:
    print(f"\n--- {name} ---", flush=True)

    _reset_peak()
    caches = build_caches_fn()
    out_text, n_tok, elapsed = _generate(model, tokenizer, PROMPT, max_tokens, caches)
    throughput = n_tok / max(elapsed, 1e-6)
    peak_mib = _peak_mib()

    ppl_caches = build_caches_fn()
    perplexity = _cache_aware_perplexity(model, tokenizer, PROMPT, ppl_caches, ppl_tokens)

    full_kv_ratio = estimated_full_kv_ratio(caches, name == "fp16-baseline")
    key_ratio, value_ratio = estimated_split_kv_ratios(caches)
    recon_error = _reconstruction_error(model, tokenizer, PROMPT, build_caches_fn, ppl_tokens)
    values = metrics(
        throughput_tokens_per_second=throughput,
        peak_memory_mib=peak_mib,
        elapsed_seconds=elapsed,
        tokens_generated=n_tok,
        prompt_tokens=len(tokenizer.encode(PROMPT)),
        key_compression_ratio=key_ratio,
        value_compression_ratio=value_ratio,
        full_kv_compression_ratio=full_kv_ratio,
        effective_bits_per_element=16 / full_kv_ratio if full_kv_ratio else None,
        perplexity=perplexity if math.isfinite(perplexity) else None,
        key_reconstruction_mse=recon_error if math.isfinite(recon_error) else None,
    )
    print(
        f"  {n_tok} tok in {elapsed:.2f}s ({throughput:.1f} tok/s) "
        f"peak={peak_mib:.0f} MiB  estimated full KV={full_kv_ratio} "
        f"ppl={perplexity:.3f} key_mse={recon_error:.6f}",
        flush=True,
    )
    return {"name": name, "metrics": values, "sample_output": out_text[:300]}


def _software():
    versions = {"python": platform.python_version()}
    for key, distribution in (
        ("mlx", "mlx"),
        ("mlx_lm", "mlx-lm"),
        ("veloxquant_mlx", "VeloxQuant-MLX"),
    ):
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def _git_commit():
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> int:
    _ensure_path()
    parser = argparse.ArgumentParser(
        description="Uniform vs. adaptive (age-tiered) KV precision benchmark (issue #256)"
    )
    parser.add_argument("--model", required=True, help="HF model id (mlx-community/...)")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--ppl-tokens", type=int, default=1536)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--age-recent-boundary", type=int, default=128)
    parser.add_argument("--age-mid-boundary", type=int, default=1024)
    parser.add_argument(
        "--output", default=None, help="New JSON path; existing files are never overwritten"
    )
    args = parser.parse_args()
    if args.max_tokens <= 0 or args.ppl_tokens < 4 or args.group_size <= 0:
        parser.error("max-tokens and group-size must be positive; ppl-tokens must be at least 4")
    if not 0 < args.age_recent_boundary <= args.age_mid_boundary:
        parser.error("age boundaries must satisfy 0 < recent <= mid")

    from mlx_lm import load

    print(f"Loading {args.model}...", flush=True)
    model, tokenizer = load(args.model)

    hw = _hardware()
    _, head_dim = _layers_and_head_dim(model)
    prompt_tokens = len(tokenizer.encode(PROMPT))
    print(f"  hardware={hw}")
    print(f"  head_dim={head_dim}  prompt_tokens={prompt_tokens}  ppl_tokens={args.ppl_tokens}")
    print(
        f"  age_recent_boundary={args.age_recent_boundary}  "
        f"age_mid_boundary={args.age_mid_boundary}"
    )

    configs = [
        (
            "fp16-baseline",
            lambda: _build_fp16_caches(model),
        ),
        (
            "uniform-int4",
            lambda: _build_kivi_uniform_caches(model, bits=4, group_size=args.group_size),
        ),
        (
            "age-tiered-8-4-2",
            lambda: _build_age_tiered_caches(
                model,
                args.age_recent_boundary,
                args.age_mid_boundary,
                bits_recent=8,
                bits_mid=4,
                bits_old=2,
                group_size=args.group_size,
            ),
        ),
    ]

    results = [
        _run_config(model, tokenizer, name, build_fn, args.max_tokens, args.ppl_tokens)
        for name, build_fn in configs
    ]

    run = new_run(
        benchmark="age_tiered",
        model=args.model,
        hardware=hw,
        software=_software(),
        configuration={
            "max_tokens": args.max_tokens,
            "ppl_tokens": args.ppl_tokens,
            "group_size": args.group_size,
            "age_recent_boundary": args.age_recent_boundary,
            "age_mid_boundary": args.age_mid_boundary,
            "age_bits": [8, 4, 2],
            "sampling": "mlx_lm.generate_step default",
            "uniform_kivi_seed_base": 42,
            "warmup_runs": 0,
            "measured_runs": 1,
            "git_commit": _git_commit(),
        },
        dataset={
            "source": "benchmark_scripts/benchmark_age_tiered.py:PROMPT",
            "prompt_sha256": prompt_hash(PROMPT),
            "prompt_tokens": prompt_tokens,
        },
        results=results,
    )
    run["measurement_notes"] = [
        "Compression ratios estimate packed storage; they do not measure resident memory.",
        "Age-tiered accounting excludes quantizer metadata and live raw/dequantized buffers.",
        "Peak memory is MLX peak allocation during generation, including model allocations.",
        "Throughput includes prefill and generation; generated token IDs exclude EOS.",
        "Reconstruction MSE compares returned keys against fp16 keys across layers.",
        "Perplexity and reconstruction use the first ppl_tokens of the same prompt.",
    ]
    out_path = write_results(run, path=args.output)
    print(f"\nResults: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
