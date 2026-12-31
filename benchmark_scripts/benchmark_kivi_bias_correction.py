"""Paired NLL, throughput, and memory benchmark for KIVI attention-score bias correction (#1059).

Evaluates Tuncer et al. (2026) RTN key quantization bias correction
(arXiv:2605.26266) across four arms:

  * ``fp16``             — plain mlx_lm FP16 KVCache (reference)
  * ``kivi``             — baseline KIVI (``kivi_bias_correction=False``)
  * ``kivi_bias_taylor`` — KIVI + 2nd-order Taylor bias correction
  * ``kivi_bias_exact``  — KIVI + exact uniform-dither CGF bias correction

Part 1 (quality): paired teacher-forced next-token NLL over continuation
tokens after a quantized prefix, across three distinct repository documents
(README.md, CHANGELOG.md, CITATIONS.md), reporting mean NLL, paired delta vs
FP16 and vs baseline KIVI with 95% bootstrap CIs, KL(p_fp16 || p_arm), and
top-1 token agreement with FP16 at both INT2 and INT4.

Part 2 (speed & memory): isolated per-arm subprocesses in alternating order
measuring cache held MB, peak MB above weights, prefill tok/s, and decode
tok/s.

Usage:
    .venv/bin/python benchmark_scripts/benchmark_kivi_bias_correction.py \
        --model mlx-community/Qwen3-4B-4bit \
        --output figures/kivi_bias_correction/qwen3-4b-4bit/results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARMS = ("fp16", "kivi", "kivi_bias_taylor", "kivi_bias_exact")
PASSAGE_FILES = ("README.md", "CHANGELOG.md", "CITATIONS.md")
PREFILL_CHUNK = 256


def _hardware_meta() -> dict[str, object]:
    chip = platform.processor()
    ram_gb: float | None = None
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        ram_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        ram_gb = round(ram_bytes / (1024**3), 1)
    except Exception:
        pass
    import mlx.core as mx
    import mlx_lm

    return {
        "chip": chip,
        "ram_gb": ram_gb,
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "mlx": getattr(mx, "__version__", "unknown"),
        "mlx_lm": getattr(mlx_lm, "__version__", "unknown"),
    }


def _build_cache(model, arm: str, bits: int, group_size: int, residual_length: int):
    from mlx_lm.models.cache import make_prompt_cache

    from veloxquant_mlx import KVCacheBuilder, KVCacheConfig

    if arm == "fp16":
        return make_prompt_cache(model)
    bias_on = arm in ("kivi_bias_taylor", "kivi_bias_exact")
    mode = "exact" if arm == "kivi_bias_exact" else "taylor"
    cfg = KVCacheConfig(
        method="kivi",
        bit_width_inlier=bits,
        kivi_group_size=group_size,
        residual_length=residual_length,
        kivi_bias_correction=bias_on,
        kivi_bias_correction_mode=mode,
    )
    return KVCacheBuilder.for_model(model, cfg)


def _boot_ci(diffs: np.ndarray, iters: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(iters, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _eval_passage_nll(
    model,
    ids: list[int],
    *,
    prefix_tokens: int,
    eval_tokens: int,
    arm: str,
    bits: int,
    group_size: int,
    residual_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (per_token_nll, top1_tokens, log_probs_topk) over eval_tokens."""
    import mlx.core as mx

    caches = _build_cache(model, arm, bits, group_size, residual_length)
    prefix = ids[:prefix_tokens]
    for i in range(0, len(prefix), PREFILL_CHUNK):
        logits = model(mx.array(prefix[i : i + PREFILL_CHUNK])[None], cache=caches)
        mx.eval(logits[:, -1], [c.state for c in caches])

    nlls = np.empty(eval_tokens, dtype=np.float64)
    top1 = np.empty(eval_tokens, dtype=np.int64)
    # Keep full float32 log-probs for exact KL computation against FP16.
    # For 256 tokens * 152k vocab * 4B = ~155 MB max, stream KL externally or
    # store per-token logprobs only for small vocab; here return logprobs array.
    logprobs_list: list[np.ndarray] = []

    cur_logits = logits[0, -1].astype(mx.float32)
    for t in range(eval_tokens):
        target = ids[prefix_tokens + t]
        lp = cur_logits - mx.logsumexp(cur_logits, axis=-1, keepdims=True)
        nll = -lp[target]
        pred = mx.argmax(cur_logits, axis=-1)
        mx.eval(nll, pred, lp)
        nlls[t] = float(nll.item())
        top1[t] = int(pred.item())
        logprobs_list.append(np.array(lp, dtype=np.float32))

        if t + 1 < eval_tokens:
            next_logits = model(mx.array([[target]]), cache=caches)
            cur_logits = next_logits[0, -1].astype(mx.float32)

    del caches
    mx.clear_cache()
    return nlls, top1, np.stack(logprobs_list, axis=0)


def run_quality(args: argparse.Namespace) -> dict:
    import mlx.core as mx
    from mlx_lm import load

    from veloxquant_mlx.metal.fused_sdpa import patch_mlx_lm_for_fused_sdpa, unpatch_mlx_lm

    model, tok = load(args.model)
    mx.eval(model.parameters())

    passages: list[tuple[str, list[int]]] = []
    need = args.prefix_tokens + args.eval_tokens + 1
    for rel in PASSAGE_FILES:
        ids = tok.encode((ROOT / rel).read_text(encoding="utf-8"))[:need]
        if len(ids) < need:
            raise SystemExit(f"{rel} only has {len(ids)} tokens (need {need})")
        passages.append((rel, ids))

    unpatch_mlx_lm()
    patch_mlx_lm_for_fused_sdpa()
    try:
        # Compute FP16 reference once across all passages.
        fp16_nlls_all: list[np.ndarray] = []
        fp16_top1_all: list[np.ndarray] = []
        fp16_lp_all: list[np.ndarray] = []
        for _, ids in passages:
            nlls, top1, lps = _eval_passage_nll(
                model,
                ids,
                prefix_tokens=args.prefix_tokens,
                eval_tokens=args.eval_tokens,
                arm="fp16",
                bits=4,
                group_size=args.group_size,
                residual_length=args.residual_length,
            )
            fp16_nlls_all.append(nlls)
            fp16_top1_all.append(top1)
            fp16_lp_all.append(lps)

        fp16_nlls = np.concatenate(fp16_nlls_all)
        fp16_top1 = np.concatenate(fp16_top1_all)

        by_bits: dict[str, dict] = {}
        for bits in args.bits:
            arm_nlls: dict[str, np.ndarray] = {"fp16": fp16_nlls}
            arm_summary: dict[str, dict] = {
                "fp16": {
                    "mean_nll": float(fp16_nlls.mean()),
                    "ppl": float(np.exp(fp16_nlls.mean())),
                    "delta_vs_fp16": 0.0,
                    "delta_vs_fp16_ci95": [0.0, 0.0],
                    "mean_kl_from_fp16": 0.0,
                    "top1_match_fp16": 1.0,
                }
            }
            for arm in ("kivi", "kivi_bias_taylor", "kivi_bias_exact"):
                nlls_parts: list[np.ndarray] = []
                top1_parts: list[np.ndarray] = []
                kls_parts: list[np.ndarray] = []
                for p_idx, (_, ids) in enumerate(passages):
                    nlls, top1, lps = _eval_passage_nll(
                        model,
                        ids,
                        prefix_tokens=args.prefix_tokens,
                        eval_tokens=args.eval_tokens,
                        arm=arm,
                        bits=bits,
                        group_size=args.group_size,
                        residual_length=args.residual_length,
                    )
                    ref_lp = fp16_lp_all[p_idx]
                    p_ref = np.exp(ref_lp)
                    kl = np.sum(p_ref * (ref_lp - lps), axis=-1)
                    nlls_parts.append(nlls)
                    top1_parts.append(top1)
                    kls_parts.append(kl)

                nlls_cat = np.concatenate(nlls_parts)
                top1_cat = np.concatenate(top1_parts)
                kl_cat = np.concatenate(kls_parts)
                arm_nlls[arm] = nlls_cat

                d_fp16 = nlls_cat - fp16_nlls
                ci_fp16 = _boot_ci(d_fp16)
                entry = {
                    "mean_nll": float(nlls_cat.mean()),
                    "ppl": float(np.exp(nlls_cat.mean())),
                    "delta_vs_fp16": float(d_fp16.mean()),
                    "delta_vs_fp16_ci95": [ci_fp16[0], ci_fp16[1]],
                    "mean_kl_from_fp16": float(kl_cat.mean()),
                    "top1_match_fp16": float(np.mean(top1_cat == fp16_top1)),
                }
                if arm != "kivi":
                    d_kivi = nlls_cat - arm_nlls["kivi"]
                    ci_kivi = _boot_ci(d_kivi)
                    entry["delta_vs_kivi"] = float(d_kivi.mean())
                    entry["delta_vs_kivi_ci95"] = [ci_kivi[0], ci_kivi[1]]
                    entry["token_win_rate_vs_kivi"] = float(np.mean(d_kivi < 0.0))
                arm_summary[arm] = entry
            by_bits[str(bits)] = arm_summary
    finally:
        unpatch_mlx_lm()

    return {
        "passages": list(PASSAGE_FILES),
        "prefix_tokens": args.prefix_tokens,
        "eval_tokens_per_passage": args.eval_tokens,
        "total_eval_tokens": args.eval_tokens * len(passages),
        "group_size": args.group_size,
        "residual_length": args.residual_length,
        "by_bits": by_bits,
    }


def run_perf_arm(args: argparse.Namespace) -> dict:
    import mlx.core as mx
    from mlx_lm import load

    from veloxquant_mlx.metal.fused_sdpa import patch_mlx_lm_for_fused_sdpa, unpatch_mlx_lm

    model, tok = load(args.model)
    ids = tok.encode((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))[: args.perf_prompt_tokens]
    if len(ids) < args.perf_prompt_tokens:
        raise SystemExit(f"CHANGELOG.md too short: {len(ids)} < {args.perf_prompt_tokens}")
    mx.eval(model.parameters())

    unpatch_mlx_lm()
    if args.arm != "fp16":
        patch_mlx_lm_for_fused_sdpa()
    try:
        # Warm-up outside timings so Metal shader compilation is excluded.
        warm = _build_cache(model, args.arm, args.perf_bits, args.group_size, args.residual_length)
        mx.eval(model(mx.array(ids[:300])[None], cache=warm))
        for t in ids[300:320]:
            mx.eval(model(mx.array([[t]]), cache=warm))
        del warm
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()

        caches = _build_cache(
            model, args.arm, args.perf_bits, args.group_size, args.residual_length
        )
        t0 = time.perf_counter()
        for i in range(0, len(ids), 512):
            logits = model(mx.array(ids[i : i + 512])[None], cache=caches)
            mx.eval(logits[:, -1], [c.state for c in caches])
        prefill_s = time.perf_counter() - t0
        token = int(mx.argmax(logits[0, -1]).item())
        del logits

        out = [token]
        t0 = time.perf_counter()
        for _ in range(args.perf_decode_tokens):
            logits = model(mx.array([[token]]), cache=caches)
            token = int(mx.argmax(logits[0, -1]).item())
            out.append(token)
        decode_s = time.perf_counter() - t0
        last = logits[0, -1].astype(mx.float32)
        mx.eval(last)
        peak = mx.get_peak_memory() - base
        del logits
        mx.synchronize()
        mx.clear_cache()
        held = mx.get_active_memory() - base - last.nbytes
    finally:
        unpatch_mlx_lm()

    return {
        "arm": args.arm,
        "tokens": out,
        "last_logits_checksum": [float(mx.sum(last).item()), float(mx.max(last).item())],
        "held_mb": held / 1e6,
        "peak_mb": peak / 1e6,
        "prefill_tok_s": len(ids) / prefill_s,
        "decode_tok_s": args.perf_decode_tokens / decode_s,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-4bit")
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--residual-length", type=int, default=128)
    ap.add_argument("--prefix-tokens", type=int, default=1024)
    ap.add_argument("--eval-tokens", type=int, default=256)
    ap.add_argument("--perf-bits", type=int, default=2)
    ap.add_argument("--perf-prompt-tokens", type=int, default=2048)
    ap.add_argument("--perf-decode-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--arm", choices=ARMS, help="internal: run one perf arm in this process")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    if args.arm:
        print("RESULT " + json.dumps(run_perf_arm(args)))
        return

    print(f"=== KIVI Bias Correction Benchmark: {args.model} ===", flush=True)
    hw = _hardware_meta()
    quality = run_quality(args)

    runs: dict[str, list[dict]] = {a: [] for a in ARMS}
    for rep in range(args.repeats):
        order = ARMS if rep % 2 == 0 else ARMS[::-1]
        for arm in order:
            cmd = [
                sys.executable,
                __file__,
                "--arm",
                arm,
                "--model",
                args.model,
                "--perf-bits",
                str(args.perf_bits),
                "--group-size",
                str(args.group_size),
                "--residual-length",
                str(args.residual_length),
                "--perf-prompt-tokens",
                str(args.perf_prompt_tokens),
                "--perf-decode-tokens",
                str(args.perf_decode_tokens),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            line = next((x for x in res.stdout.splitlines() if x.startswith("RESULT ")), None)
            if line is None:
                raise SystemExit(f"perf arm {arm} failed:\n{res.stderr[-3000:]}")
            runs[arm].append(json.loads(line[7:]))

    perf_arms: dict[str, dict] = {}
    for arm, rs in runs.items():
        med = {
            k: statistics.median(r[k] for r in rs)
            for k in ("held_mb", "peak_mb", "prefill_tok_s", "decode_tok_s")
        }
        perf_arms[arm] = {
            **med,
            "decode_min": min(r["decode_tok_s"] for r in rs),
            "decode_max": max(r["decode_tok_s"] for r in rs),
            "prefill_min": min(r["prefill_tok_s"] for r in rs),
            "prefill_max": max(r["prefill_tok_s"] for r in rs),
        }

    summary = {
        "model": args.model,
        "hardware": hw,
        "quality": quality,
        "performance": {
            "bits": args.perf_bits,
            "prompt_tokens": args.perf_prompt_tokens,
            "decode_tokens": args.perf_decode_tokens,
            "repeats": args.repeats,
            "arms": perf_arms,
        },
    }

    print("\n--- Quality (Paired Teacher-Forced NLL) ---")
    for b_str, arms_q in quality["by_bits"].items():
        print(f"\nINT{b_str} (n={quality['total_eval_tokens']} tokens across 3 passages):")
        print("| arm | NLL | PPL | dNLL vs FP16 (95% CI) | dNLL vs KIVI (95% CI) | KL | Top-1 |")
        print("|---|---:|---:|---|---|---:|---:|")
        for arm in ARMS:
            r = arms_q[arm]
            ci_f = f"[{r['delta_vs_fp16_ci95'][0]:+.4f}, {r['delta_vs_fp16_ci95'][1]:+.4f}]"
            if "delta_vs_kivi" in r:
                ci_k = f"{r['delta_vs_kivi']:+.4f} [{r['delta_vs_kivi_ci95'][0]:+.4f}, {r['delta_vs_kivi_ci95'][1]:+.4f}]"
            else:
                ci_k = "-"
            print(
                f"| {arm} | {r['mean_nll']:.4f} | {r['ppl']:.3f} | "
                f"{r['delta_vs_fp16']:+.4f} {ci_f} | {ci_k} | "
                f"{r['mean_kl_from_fp16']:.4f} | {r['top1_match_fp16']:.1%} |"
            )

    print(
        f"\n--- Performance (INT{args.perf_bits}, prompt={args.perf_prompt_tokens}, "
        f"decode={args.perf_decode_tokens}, repeats={args.repeats}) ---"
    )
    print("| arm | cache held MB | peak above weights MB | prefill tok/s | decode tok/s |")
    print("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        p = perf_arms[arm]
        print(
            f"| {arm} | {p['held_mb']:.1f} | {p['peak_mb']:.1f} | "
            f"{p['prefill_tok_s']:.1f} | {p['decode_tok_s']:.1f} "
            f"({p['decode_min']:.1f}-{p['decode_max']:.1f}) |"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
