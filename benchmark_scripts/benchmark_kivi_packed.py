"""fp16 vs KIVI vs packed KIVI on a real model: memory, speed, identical output.

Each (arm, repeat) runs in its own process so peak memory is clean; arm order
alternates between repeats so timing drift does not favour one arm.

    HF_HUB_OFFLINE=1 .venv/bin/python benchmark_scripts/benchmark_kivi_packed.py \
        --model mlx-community/Qwen3-4B-4bit --bits 4 --prompt-tokens 8192
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARMS = ("fp16", "kivi", "kivi_packed")
CHUNK = 512


def run_arm(args: argparse.Namespace) -> dict:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    from veloxquant_mlx import KVCacheBuilder, KVCacheConfig

    model, tok = load(args.model)
    ids = tok.encode((ROOT / "CHANGELOG.md").read_text())[: args.prompt_tokens]
    if len(ids) < args.prompt_tokens:
        raise SystemExit(f"prompt text too short: {len(ids)} tokens")
    mx.eval(model.parameters())

    def build():
        if args.arm == "fp16":
            return make_prompt_cache(model)
        cfg = KVCacheConfig(
            method="kivi",
            bit_width_inlier=args.bits,
            kivi_group_size=32,
            residual_length=128,
            kivi_packed_storage=args.arm == "kivi_packed",
        )
        return KVCacheBuilder.for_model(model, cfg)

    # Warm-up on a throwaway cache so shader compiles are outside the timings.
    warm = build()
    mx.eval(model(mx.array(ids[:300])[None], cache=warm))
    for t in ids[300:340]:
        mx.eval(model(mx.array([[t]]), cache=warm))
    del warm
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()

    caches = build()
    t0 = time.perf_counter()
    for i in range(0, len(ids), CHUNK):
        logits = model(mx.array(ids[i : i + CHUNK])[None], cache=caches)
        mx.eval(logits[:, -1], [c.state for c in caches])
    prefill_s = time.perf_counter() - t0
    token = int(mx.argmax(logits[0, -1]).item())
    del logits

    out = [token]
    t0 = time.perf_counter()
    for _ in range(args.decode_tokens):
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

    return {
        "arm": args.arm,
        "tokens": out,
        "last_logits_checksum": [float(mx.sum(last).item()), float(mx.max(last).item())],
        "held_mb": held / 1e6,
        "peak_mb": peak / 1e6,
        "prefill_tok_s": len(ids) / prefill_s,
        "decode_tok_s": args.decode_tokens / decode_s,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--arm", choices=ARMS, help="internal: run one arm in this process")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    if args.arm:
        print("RESULT " + json.dumps(run_arm(args)))
        return

    runs: dict[str, list[dict]] = {a: [] for a in ARMS}
    for rep in range(args.repeats):
        for arm in ARMS if rep % 2 == 0 else ARMS[::-1]:
            cmd = [sys.executable, __file__, "--arm", arm, "--model", args.model]
            for flag in ("bits", "prompt_tokens", "decode_tokens"):
                cmd += [f"--{flag.replace('_', '-')}", str(getattr(args, flag))]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            line = next((x for x in res.stdout.splitlines() if x.startswith("RESULT ")), None)
            if line is None:
                raise SystemExit(f"{arm} failed:\n{res.stderr[-3000:]}")
            runs[arm].append(json.loads(line[7:]))

    summary = {
        "model": args.model,
        "bits": args.bits,
        "prompt_tokens": args.prompt_tokens,
        "decode_tokens": args.decode_tokens,
        "repeats": args.repeats,
        "arms": {},
    }
    print(
        f"\n{args.model}  b={args.bits}  prompt={args.prompt_tokens}  "
        f"decode={args.decode_tokens}  repeats={args.repeats}"
    )
    print(
        "| arm | cache held MB | peak above weights MB | prefill tok/s | decode tok/s (min-max) |"
    )
    print("|---|---|---|---|---|")
    for arm, rs in runs.items():
        med = {
            k: statistics.median(r[k] for r in rs)
            for k in ("held_mb", "peak_mb", "prefill_tok_s", "decode_tok_s")
        }
        lo, hi = min(r["decode_tok_s"] for r in rs), max(r["decode_tok_s"] for r in rs)
        summary["arms"][arm] = {**med, "decode_min": lo, "decode_max": hi}
        print(
            f"| {arm} | {med['held_mb']:.0f} | {med['peak_mb']:.0f} | "
            f"{med['prefill_tok_s']:.0f} | {med['decode_tok_s']:.1f} ({lo:.1f}-{hi:.1f}) |"
        )
    same_tokens = all(
        r["tokens"] == runs["kivi"][0]["tokens"] for r in runs["kivi"] + runs["kivi_packed"]
    )
    same_logits = all(
        r["last_logits_checksum"] == runs["kivi"][0]["last_logits_checksum"]
        for r in runs["kivi"] + runs["kivi_packed"]
    )
    summary["kivi_vs_packed_identical_tokens"] = same_tokens
    summary["kivi_vs_packed_identical_logit_checksum"] = same_logits
    print(
        f"kivi vs kivi_packed: identical tokens={same_tokens}, "
        f"identical final-logit checksum={same_logits}"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
