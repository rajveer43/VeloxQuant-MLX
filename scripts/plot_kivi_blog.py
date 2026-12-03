"""Measurements and figures for the "KIVI, end to end" blog post.

Runs every experiment the post quotes, writes the raw numbers to
``figures/kivi_blog/results.json``, and renders the post's figures into
``docs-site/blog/2026-12-03-kivi-end-to-end/figures/``.

Run everything (needs the two models below in the local Hugging Face cache;
nothing is downloaded when ``HF_HUB_OFFLINE=1``)::

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/plot_kivi_blog.py

Re-draw the figures from the saved JSON without measuring again::

    .venv/bin/python scripts/plot_kivi_blog.py --plots-only

``--preview-dir DIR`` also writes a PNG copy of each SVG diagram, for checking
layout by eye.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIG_DIR = ROOT / "docs-site" / "blog" / "2026-12-03-kivi-end-to-end" / "figures"
RESULTS = ROOT / "figures" / "kivi_blog" / "results.json"

QUALITY_MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
KV_MODELS = [QUALITY_MODEL, "mlx-community/Qwen3-4B-4bit"]
TEXT_FILES = ["README.md", "CHANGELOG.md", "docs-site/docs/guides/mlx-lm-integration.md"]

PROMPT_TOKENS = 512
DECODE_TOKENS = 128

# Reference palette (light surface). Figures are opaque white so they stay
# readable on the docs site in both colour themes.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, SURFACE = "#191919", "#5f5f5f", "#e4e4e4", "#ffffff"
BLUE_LIGHT, ORANGE_LIGHT, GREY_FILL = "#d9e8fa", "#fde3d5", "#f1f1f1"
# Ordinal blue ramp for bit widths (light -> dark = more bits).
BIT_COLORS = {2: "#86b8ee", 3: "#4f95e6", 4: "#1f66bd", 8: "#0d3565"}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#bdbdbd",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


# ======================================================================
# Measurements that need no model
# ======================================================================
def kivi_config(**overrides):
    from veloxquant_mlx import KVCacheConfig

    base = {
        "method": "kivi",
        "head_dim": 128,
        "bit_width_inlier": 2,
        "kivi_group_size": 32,
        "residual_length": 128,
    }
    base.update(overrides)
    return KVCacheConfig(**base)


def kivi_cache(**overrides):
    from veloxquant_mlx.cache.kivi_cache import KIVIKVCache

    return KIVIKVCache(kivi_config(**overrides))


def measure_worked_example() -> dict:
    import mlx.core as mx

    group = [0.10, 0.90, -0.30, 0.55]
    cache = kivi_cache(head_dim=4, kivi_group_size=4, use_metal_kernels=False)
    recon = cache._quant_dequant_along(mx.array(group).reshape(1, 4), axis=-1)
    z, hi = min(group), max(group)
    s = (hi - z) / 3
    codes = [int(np.clip(np.rint((v - z) / s), 0, 3)) for v in group]
    return {
        "group": group,
        "zero": z,
        "scale": s,
        "codes": codes,
        "recon_from_cache": [round(float(v), 6) for v in recon.reshape(-1).tolist()],
    }


def measure_error_model() -> list[dict]:
    """Empirical MSE of min/max group quantization divided by E[s^2/12]."""
    import mlx.core as mx

    rng = np.random.default_rng(0)
    rows = []
    for dist in ("uniform", "gaussian"):
        for b in (2, 4, 8):
            for g in (8, 32, 128):
                n_groups = 4000
                if dist == "uniform":
                    x = rng.uniform(-1, 1, size=(n_groups, g))
                else:
                    x = rng.standard_normal((n_groups, g))
                x = x.astype(np.float32)
                cache = kivi_cache(
                    head_dim=g,
                    bit_width_inlier=b,
                    kivi_group_size=g,
                    use_metal_kernels=False,
                )
                y = np.array(cache._quant_dequant_along(mx.array(x), axis=-1))
                s = (x.max(1) - x.min(1)) / (2**b - 1)
                err = y - x
                rows.append(
                    {
                        "dist": dist,
                        "b": b,
                        "g": g,
                        "mse": float(np.mean(err**2)),
                        "pred_s2_12": float(np.mean(s**2) / 12),
                        "ratio": float(np.mean(err**2) / (np.mean(s**2) / 12)),
                        "max_abs_err_over_half_step": float(np.max(np.abs(err).max(1) / (s / 2))),
                    }
                )
    return rows


def measure_outlier_synthetic() -> dict:
    """256 tokens x 128 channels of unit noise, three channels scaled 25x."""
    import mlx.core as mx

    outliers = [3, 41, 97]
    normal = [i for i in range(128) if i not in outliers]
    out: dict = {"outlier_channels": outliers, "scale_factor": 25, "seeds": 5, "rows": []}
    for b in (2, 4):
        acc = {"per_channel": [], "per_token": [], "flat_per_channel": [], "flat_per_token": []}
        for seed in range(5):
            rng = np.random.default_rng(seed)
            flat = rng.standard_normal((1, 1, 256, 128)).astype(np.float32)
            keys = flat.copy()
            keys[..., outliers] *= 25
            cache = kivi_cache(bit_width_inlier=b, use_metal_kernels=False)
            for name, data in (("", keys), ("flat_", flat)):
                for axis_name, axis in (("per_channel", -2), ("per_token", -1)):
                    rec = np.array(cache._quant_dequant_along(mx.array(data), axis=axis))
                    acc[name + axis_name].append(float(np.mean((rec - data)[..., normal] ** 2)))
        out["rows"].append({"b": b, **{k: float(np.mean(v)) for k, v in acc.items()}})
    return out


def measure_frontier() -> dict:
    import mlx.core as mx

    def push(c, n):
        k = mx.random.normal((1, 2, n, 128)).astype(mx.float16)
        c.update_and_fetch(k, k)
        mx.eval(c.keys, c.values)

    def snap(c, label):
        return {
            "event": label,
            "offset": c.offset,
            "frontier": c._n_quantized,
            "tail": c.offset - c._n_quantized,
        }

    mx.random.seed(0)
    c = kivi_cache()
    trace = []
    for label, n, times in (
        ("prefill 100", 100, 1),
        ("+60 tokens", 60, 1),
        ("+1 token", 1, 1),
        ("+31 single tokens", 1, 31),
        ("+1 token", 1, 1),
    ):
        for _ in range(times):
            push(c, n)
        trace.append(snap(c, label))

    c = kivi_cache()
    trim = []
    push(c, 400)
    trim.append(snap(c, "prefill 400"))
    c.trim(200)
    trim.append(snap(c, "trim(200)"))
    push(c, 1)
    trim.append(snap(c, "+1 token"))
    return {"trace": trace, "trim": trim}


def accounted_ratio(n: int, b: int, g: int, r: int) -> float:
    """Closed form of ``effective_compression_ratio`` (D divisible by g)."""
    nq = (max(0, n - r) // g) * g
    return 16 * n / (nq * (b + 32 / g) + (n - nq) * 16)


def measure_accounting() -> dict:
    import mlx.core as mx

    mx.random.seed(0)
    rows = []
    for b in (2, 3, 4):
        c = kivi_cache(bit_width_inlier=b)
        k = mx.random.normal((1, 2, 2048, 128)).astype(mx.float16)
        c.update_and_fetch(k, k)
        mx.eval(c.keys, c.values)
        rows.append(
            {
                "b": b,
                "live_key_bytes": int(c.keys.nbytes),
                "live_key_dtype": str(c.keys.dtype),
                "accounted_key_bytes": c.compressed_key_bytes,
                "accounted_value_bytes": c.compressed_value_bytes,
                "residual_fp16_bytes": c.residual_fp16_bytes,
                "ratio_from_cache": c.effective_compression_ratio,
                "ratio_closed_form": accounted_ratio(2048, b, 32, 128),
            }
        )

    # Closed form against the cache across many lengths.
    worst = 0.0
    for n in (64, 129, 160, 500, 1000, 3001):
        for r in (0, 32, 128):
            c = kivi_cache(residual_length=r, use_metal_kernels=False)
            k = mx.zeros((1, 2, n, 128), dtype=mx.float16)
            c.update_and_fetch(k, k)
            worst = max(worst, abs(c.effective_compression_ratio - accounted_ratio(n, 2, 32, r)))
    return {"rows": rows, "closed_form_max_abs_diff": worst}


def measure_resident_memory() -> dict:
    """Active MLX memory held by 16 layers of cache after 4096 tokens."""
    import gc

    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    layers, heads, dim, total, chunk = 16, 8, 64, 4096, 512

    def active():
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        return mx.get_active_memory()

    out = {"layers": layers, "kv_heads": heads, "head_dim": dim, "tokens": total}
    for kind in ("fp16", "kivi"):
        mx.random.seed(0)
        base = active()
        if kind == "fp16":
            caches = [KVCache() for _ in range(layers)]
        else:
            caches = [kivi_cache(head_dim=dim) for _ in range(layers)]
        for _ in range(total // chunk):
            k = mx.random.normal((1, heads, chunk, dim)).astype(mx.float16)
            v = mx.random.normal((1, heads, chunk, dim)).astype(mx.float16)
            for c in caches:
                c.update_and_fetch(k, v)
            mx.eval([(c.keys, c.values) for c in caches])
        del k, v
        out[f"{kind}_active_bytes"] = int(active() - base)
        if kind == "kivi":
            out["kivi_accounted_bytes"] = int(
                sum(
                    c.compressed_key_bytes + c.compressed_value_bytes + c.residual_fp16_bytes
                    for c in caches
                )
            )
            out["kivi_ratio"] = caches[0].effective_compression_ratio
        # ``c`` must go too: a surviving loop variable keeps one layer's
        # buffers alive and lowers the next arm's measured delta.
        del caches, c
    return out


def measure_kernels() -> list[dict]:
    """Interleaved MLX-vs-Metal timing over a rotating input pool."""
    import mlx.core as mx

    from veloxquant_mlx.metal.kernels import kivi_group_quant_dequant

    cache = kivi_cache(use_metal_kernels=False)
    rng = np.random.default_rng(0)
    rows = []
    for s in (32, 512, 2048):
        pool = [mx.array(rng.standard_normal((1, 8, s, 128)).astype(np.float16)) for _ in range(20)]
        mx.eval(*pool)
        for axis in (-2, -1):

            def ref(i, p=pool, a=axis):
                return cache._quant_dequant_along(p[i % len(p)], axis=a)

            def ker(i, p=pool, a=axis):
                return kivi_group_quant_dequant(p[i % len(p)], axis=a, group_size=32, levels=3)

            for i in range(100):
                mx.eval(ref(i))
                mx.eval(ker(i))
            mx.synchronize()

            def sample(fn, off, iters=50):
                mx.synchronize()
                t0 = time.perf_counter()
                for i in range(iters):
                    mx.eval(fn(i + off))
                mx.synchronize()
                return (time.perf_counter() - t0) / iters * 1e3

            a_s, b_s = [], []
            for rep in range(9):
                a_s.append(sample(ref, rep * 7))
                b_s.append(sample(ker, rep * 7))
            identical = bool(mx.array_equal(ref(0), ker(0)).item())
            rows.append(
                {
                    "S": s,
                    "axis": axis,
                    "mlx_ms": float(np.median(a_s)),
                    "metal_ms": float(np.median(b_s)),
                    "speedup": float(np.median(a_s) / np.median(b_s)),
                    "bit_identical": identical,
                }
            )
    return rows


# ======================================================================
# Measurements on real models
# ======================================================================
def load_texts(tokenizer, n_tokens: int) -> list[list[int]]:
    out = []
    for name in TEXT_FILES:
        ids = tokenizer.encode((ROOT / name).read_text())
        if len(ids) < n_tokens:
            raise RuntimeError(f"{name} has only {len(ids)} tokens, need {n_tokens}")
        out.append(ids[:n_tokens])
    return out


def measure_real_kv() -> dict:
    """Capture real K/V tensors and compare the two grouping axes on them."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    out = {}
    for name in KV_MODELS:
        model, tok = load(name)
        ids = load_texts(tok, 640)[0]
        caches = make_prompt_cache(model)
        mx.eval(model(mx.array(ids)[None], cache=caches))
        ks = [c.keys[..., : c.offset, :].astype(mx.float32) for c in caches]
        vs = [c.values[..., : c.offset, :].astype(mx.float32) for c in caches]
        head_dim = ks[0].shape[-1]
        entry: dict = {
            "tokens": len(ids),
            "layers": len(caches),
            "kv_heads": ks[0].shape[1],
            "head_dim": head_dim,
            "native_dtype": str(caches[0].keys.dtype),
        }
        for label, tensors in (("keys", ks), ("values", vs)):
            ratios = []
            for t in tensors:
                rms = np.sqrt(np.mean(np.array(t)[0] ** 2, axis=1))  # [H, D]
                ratios.extend((rms.max(1) / np.median(rms, axis=1)).tolist())
            entry[f"{label}_channel_rms_max_over_median"] = float(np.median(ratios))
            mid = len(tensors) // 2
            rms = np.sqrt(np.mean(np.array(tensors[mid])[0, 0] ** 2, axis=0))
            entry[f"{label}_example_layer"] = mid
            entry[f"{label}_example_channel_rms"] = rms.tolist()
        errors = []
        for b in (2, 4):
            cache = kivi_cache(head_dim=head_dim, bit_width_inlier=b, use_metal_kernels=False)
            for label, tensors in (("keys", ks), ("values", vs)):
                for axis_name, axis in (("per_channel", -2), ("per_token", -1)):
                    rel = []
                    for t in tensors:
                        rec = cache._quant_dequant_along(t, axis=axis)
                        rel.append(
                            float(mx.linalg.norm((rec - t).reshape(-1)).item())
                            / float(mx.linalg.norm(t.reshape(-1)).item())
                        )
                    errors.append(
                        {
                            "b": b,
                            "tensor": label,
                            "axis": axis_name,
                            "rel_error_mean": float(np.mean(rel)),
                        }
                    )
        entry["reconstruction"] = errors
        out[name] = entry
        del model, caches, ks, vs
        mx.clear_cache()
    return out


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max()
    return logits - m - np.log(np.exp(logits - m).sum())


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _last_logits(model, caches, ids):
    import mlx.core as mx

    out = model(mx.array(ids)[None], cache=caches)[0, -1].astype(mx.float32)
    mx.eval(out)
    return np.array(out)


def teacher_forced(model, caches, ids, prompt, steps):
    """Prefill ``prompt`` tokens, then feed the true text one token at a time."""
    logits = [_last_logits(model, caches, ids[:prompt])]
    for t in range(steps - 1):
        logits.append(_last_logits(model, caches, ids[prompt + t : prompt + t + 1]))
    return logits


def score(logits, ref, ids, prompt):
    nll = [-float(_log_softmax(x)[ids[prompt + i]]) for i, x in enumerate(logits)]
    return {
        "cos": [_cos(x, y) for x, y in zip(logits, ref, strict=True)],
        "top1": [int(x.argmax() == y.argmax()) for x, y in zip(logits, ref, strict=True)],
        "nll": nll,
    }


def _axis_cache_class():
    from veloxquant_mlx.cache.kivi_cache import KIVIKVCache

    class AxisKIVI(KIVIKVCache):
        """KIVI with the grouping axes chosen per experiment (-2 or -1)."""

        def __init__(self, config, key_axis, value_axis):
            super().__init__(config)
            self.key_axis, self.value_axis = key_axis, value_axis

        def _quant_dequant_along(self, x, axis):
            chosen = self.key_axis if axis == -2 else self.value_axis
            return super()._quant_dequant_along(x, chosen)

    return AxisKIVI


def measure_quality() -> dict:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    from veloxquant_mlx import KVCacheBuilder

    model, tok = load(QUALITY_MODEL)
    n_layers = len(model.layers)
    head_dim = model.args.hidden_size // model.args.num_attention_heads
    texts = load_texts(tok, PROMPT_TOKENS + DECODE_TOKENS + 1)
    AxisKIVI = _axis_cache_class()

    def kivi_caches(b, r=128, key_axis=None, value_axis=None):
        cfg = kivi_config(head_dim=head_dim, bit_width_inlier=b, residual_length=r)
        if key_axis is None:
            return KVCacheBuilder.for_model(model, cfg)
        return [AxisKIVI(cfg, key_axis, value_axis) for _ in range(n_layers)]

    out: dict = {
        "model": QUALITY_MODEL,
        "head_dim": head_dim,
        "prompt_tokens": PROMPT_TOKENS,
        "decode_tokens": DECODE_TOKENS,
        "texts": TEXT_FILES,
        "teacher_forced": {},
        "axis_ablation": {},
        "one_shot_prefill": {},
    }
    refs, arms, noise = [], {}, []
    for ids in texts:
        ref = teacher_forced(model, make_prompt_cache(model), ids, PROMPT_TOKENS, DECODE_TOKENS)
        refs.append(ref)
        base = score(ref, ref, ids, PROMPT_TOKENS)
        arms.setdefault("fp16", []).append(base)
        # Noise floor: same fp16 model, one-shot instead of token by token.
        full = model(
            mx.array(ids[: PROMPT_TOKENS + DECODE_TOKENS - 1])[None],
            cache=make_prompt_cache(model),
        )[0, PROMPT_TOKENS - 1 :].astype(mx.float32)
        mx.eval(full)
        full = list(np.array(full))
        s = score(full, ref, ids, PROMPT_TOKENS)
        noise.append(
            {
                "min_cos": min(s["cos"]),
                "mean_nll_delta": float(np.mean(s["nll"]) - np.mean(base["nll"])),
                "max_abs_logit_diff": float(
                    max(np.abs(a - b).max() for a, b in zip(full, ref, strict=True))
                ),
            }
        )
        for b in (2, 3, 4, 8):
            got = teacher_forced(model, kivi_caches(b), ids, PROMPT_TOKENS, DECODE_TOKENS)
            arms.setdefault(f"b{b}", []).append(score(got, ref, ids, PROMPT_TOKENS))
        print("  teacher-forced text done", flush=True)
    out["noise_floor_fp16_rechunk"] = noise
    for arm, runs in arms.items():
        out["teacher_forced"][arm] = {
            "cos_by_step": np.mean([r["cos"] for r in runs], axis=0).tolist(),
            "mean_cos": float(np.mean([r["cos"] for r in runs])),
            "top1_agreement": float(np.mean([r["top1"] for r in runs])),
            "mean_nll": float(np.mean([r["nll"] for r in runs])),
            "mean_nll_per_text": [float(np.mean(r["nll"])) for r in runs],
        }

    # Which axis should keys and values use?
    combos = {
        "K-channel / V-token (KIVI)": (-2, -1),
        "K-token / V-token": (-1, -1),
        "K-channel / V-channel": (-2, -2),
        "K-token / V-channel": (-1, -2),
    }
    for b in (2, 4):
        for label, (ka, va) in combos.items():
            runs = []
            for ids, ref in zip(texts, refs, strict=True):
                got = teacher_forced(
                    model,
                    kivi_caches(b, key_axis=ka, value_axis=va),
                    ids,
                    PROMPT_TOKENS,
                    DECODE_TOKENS,
                )
                runs.append(score(got, ref, ids, PROMPT_TOKENS))
            out["axis_ablation"].setdefault(f"b{b}", {})[label] = {
                "mean_cos": float(np.mean([r["cos"] for r in runs])),
                "top1_agreement": float(np.mean([r["top1"] for r in runs])),
                "mean_nll": float(np.mean([r["nll"] for r in runs])),
            }
        print(f"  axis ablation b={b} done", flush=True)

    # One-shot prefill: in this cache, attention already sees quantized rows.
    n = PROMPT_TOKENS + DECODE_TOKENS
    for label, make in (
        ("fp16", lambda: make_prompt_cache(model)),
        ("b2", lambda: kivi_caches(2)),
        ("b4", lambda: kivi_caches(4)),
    ):
        nlls = []
        for ids in texts:
            lg = model(mx.array(ids[:n])[None], cache=make())[0].astype(mx.float32)
            mx.eval(lg)
            lg = np.array(lg)
            nlls.append(float(np.mean([-_log_softmax(lg[i])[ids[i + 1]] for i in range(n)])))
        out["one_shot_prefill"][label] = float(np.mean(nlls))

    # Free-running vs teacher-forced on the setup of
    # scripts/kv_bookkeeping_e2e_bench.py (random 64-token prompt, R=32).
    rng = np.random.default_rng(0)
    prompt = rng.integers(0, 100000, size=64).tolist()

    def free_run(caches, steps=64):
        seq, logits = list(prompt), [_last_logits(model, caches, prompt)]
        for _ in range(steps - 1):
            nxt = int(logits[-1].argmax())
            seq.append(nxt)
            logits.append(_last_logits(model, caches, [nxt]))
        seq.append(int(logits[-1].argmax()))
        return seq, logits

    base_seq, base_logits = free_run(make_prompt_cache(model))
    random_setup: dict = {"prompt_tokens": 64, "residual_length": 32, "steps": 64}
    for b in (2, 4, 8):
        seq, free_logits = free_run(kivi_caches(b, r=32))
        forced = teacher_forced(model, kivi_caches(b, r=32), base_seq, 64, 64)
        random_setup[f"b{b}"] = {
            "free_running_cos": [_cos(a, c) for a, c in zip(free_logits, base_logits, strict=True)],
            "teacher_forced_cos": [_cos(a, c) for a, c in zip(forced, base_logits, strict=True)],
            "free_running_token_agreement": float(
                np.mean([a == c for a, c in zip(seq[64:], base_seq[64:], strict=True)])
            ),
            "first_divergent_step": next(
                (i for i, (a, c) in enumerate(zip(seq[64:], base_seq[64:], strict=True)) if a != c),
                None,
            ),
        }
    out["random_prompt_setup"] = random_setup
    return out


def run_measurements() -> dict:
    import mlx.core as mx
    import mlx_lm

    import veloxquant_mlx

    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    res: dict = {
        "environment": {
            "chip": chip,
            "platform": platform.platform(),
            "mlx": mx.__version__,
            "mlx_lm": mlx_lm.__version__,
            "veloxquant_mlx": veloxquant_mlx.__version__,
            "git_commit": commit,
        }
    }
    for key, fn in (
        ("worked_example", measure_worked_example),
        ("error_model", measure_error_model),
        ("outlier_synthetic", measure_outlier_synthetic),
        ("frontier", measure_frontier),
        ("accounting", measure_accounting),
        ("resident_memory", measure_resident_memory),
        ("kernels", measure_kernels),
        ("real_kv", measure_real_kv),
        ("quality", measure_quality),
    ):
        print(f"measuring {key} ...", flush=True)
        res[key] = fn()
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(res, indent=2))
    return res


# ======================================================================
# Diagram helpers
# ======================================================================
def canvas(w: float, h: float):
    """A blank diagram canvas in 'inches x 10' units."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc=GREY_FILL, ec="#a9a9a9", size=10.5, weight="normal"):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec, lw=1.2)
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight=weight,
        linespacing=1.45,
    )


def arrow(ax, x0, y0, x1, y1, color=INK2):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=13,
            color=color,
            lw=1.4,
            shrinkA=0,
            shrinkB=0,
        )
    )


def cell(ax, x, y, w, h, fc, ec=SURFACE, lw=1.0):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw))


def save(fig, name: str, preview: Path | None = None):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    if name.endswith(".svg"):
        fig.savefig(path, metadata={"Date": None})
        if preview:
            preview.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview / (path.stem + ".png"), dpi=130)
    else:
        fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ======================================================================
# Diagrams (SVG)
# ======================================================================
def diagram_pipeline(preview):
    fig, ax = canvas(10, 5.6)
    ax.text(
        2,
        52.5,
        "One token's path through KIVIKVCache.update_and_fetch",
        fontsize=13,
        fontweight="bold",
        va="center",
    )
    box(ax, 2, 38, 19, 9, "attention layer\nemits k_t, v_t\n[B, H, 1, D]")
    box(ax, 27, 38, 21, 9, "1. append\nto the parent\nmlx_lm KVCache", fc=BLUE_LIGHT, ec=BLUE)
    box(ax, 54, 38, 20, 9, "2. move the frontier\nfloor((n − R) / g) · g", fc=BLUE_LIGHT, ec=BLUE)
    box(ax, 80, 38, 18, 9, "frontier\nadvanced?", fc=SURFACE, ec=BLUE, weight="bold")
    arrow(ax, 21, 42.5, 27, 42.5)
    arrow(ax, 48, 42.5, 54, 42.5)
    arrow(ax, 74, 42.5, 80, 42.5)

    box(
        ax,
        72,
        20,
        26,
        10,
        "3a. keys [lo:hi]\ngroup g tokens in one channel\nmin/max, round, rebuild",
        fc=ORANGE_LIGHT,
        ec=ORANGE,
        size=9.5,
    )
    box(
        ax,
        42,
        20,
        26,
        10,
        "3b. values [lo:hi]\ngroup g channels in one token\nmin/max, round, rebuild",
        fc=ORANGE_LIGHT,
        ec=ORANGE,
        size=9.5,
    )
    arrow(ax, 89, 38, 87, 30)
    ax.text(89.5, 34, "yes", fontsize=10, color=INK2)
    arrow(ax, 72, 25, 68, 25)

    box(
        ax,
        12,
        20,
        24,
        10,
        "4. write the rebuilt\nfp16 rows back into\nthe same buffer",
        fc=ORANGE_LIGHT,
        ec=ORANGE,
        size=10,
    )
    arrow(ax, 42, 25, 36, 25)
    box(ax, 12, 4, 24, 9, "5. update the byte\naccounting (estimate)", fc=GREY_FILL)
    box(
        ax,
        54,
        4,
        30,
        9,
        "6. return the fp16 K, V\nto standard attention",
        fc=BLUE_LIGHT,
        ec=BLUE,
        weight="bold",
    )
    arrow(ax, 24, 20, 24, 13)
    arrow(ax, 36, 8.5, 54, 8.5)
    # "no" branch: straight to the accounting step
    ax.plot([80, 76, 6, 6], [39.5, 34.5, 34.5, 8.5], color=INK2, lw=1.2, ls=(0, (4, 3)))
    arrow(ax, 6, 8.5, 12, 8.5)
    ax.text(30, 35.6, "no: nothing to quantize this step", fontsize=9.5, color=INK2)
    save(fig, "token-pipeline.svg", preview)


def diagram_grouping(preview):
    fig, ax = canvas(10, 5.4)
    ax.text(
        2,
        51,
        "Same tensor shape, two different groupings (drawn with g = 4)",
        fontsize=13,
        fontweight="bold",
        va="center",
    )
    cw, ch, cols, rows = 3.9, 3.6, 8, 8
    for panel, x0, title in (
        (0, 9, "KEYS: group runs down a channel"),
        (1, 60, "VALUES: group runs across channels"),
    ):
        y0 = 8
        ax.text(x0 + cols * cw / 2, 44.5, title, ha="center", fontsize=11.5, fontweight="bold")
        ax.text(x0 + cols * cw / 2, 40.5, "channels (D) →", ha="center", fontsize=10, color=INK2)
        ax.text(
            x0 - 3.0,
            y0 + rows * ch / 2,
            "← tokens (S)",
            rotation=90,
            va="center",
            ha="center",
            fontsize=10,
            color=INK2,
        )
        for r in range(rows):
            for c in range(cols):
                y = y0 + (rows - 1 - r) * ch
                fc = GREY_FILL
                if panel == 0 and c == 2 and r < 4:
                    fc = BLUE
                elif panel == 0 and c == 2:
                    fc = BLUE_LIGHT
                if panel == 1 and r == 2 and c < 4:
                    fc = ORANGE
                elif panel == 1 and r == 2:
                    fc = ORANGE_LIGHT
                cell(ax, x0 + c * cw, y, cw, ch, fc, lw=2.0)
    ax.text(
        9 + 8 * cw / 2,
        4.6,
        "dark blue = one group → one (zero, scale) pair",
        ha="center",
        fontsize=10,
    )
    ax.text(
        60 + 8 * cw / 2,
        4.6,
        "dark orange = one group → one (zero, scale) pair",
        ha="center",
        fontsize=10,
    )
    ax.text(
        50,
        1.2,
        "Real defaults: g = 32. A key group is 32 tokens × 1 channel; "
        "a value group is 1 token × 32 channels.",
        ha="center",
        fontsize=9.5,
        color=INK2,
    )
    save(fig, "grouping-axes.svg", preview)


def diagram_metal(preview):
    fig, ax = canvas(10, 6.4)
    ax.text(
        2,
        61,
        "The two Metal kernels map threads onto a row-contiguous [S, D] buffer",
        fontsize=13,
        fontweight="bold",
        va="center",
    )

    def grid(x0, y0, cols, rows, cw, ch, color_of, text_of=None):
        for r in range(rows):
            for c in range(cols):
                y = y0 + (rows - 1 - r) * ch
                cell(ax, x0 + c * cw, y, cw, ch, color_of(r, c), lw=2.0)
                if text_of:
                    t = text_of(r, c)
                    if t:
                        ax.text(
                            x0 + c * cw + cw / 2,
                            y + ch / 2,
                            t,
                            ha="center",
                            va="center",
                            fontsize=8.5,
                            color=SURFACE,
                            fontweight="bold",
                        )

    palette = [BLUE, "#0f8a6d", "#c9561b", "#6a4ce2"]
    # Keys: one thread per group
    ax.text(
        4, 55, "Kernel A, keys: one thread owns one whole group", fontsize=11.5, fontweight="bold"
    )
    grid(
        12,
        33,
        8,
        4,
        5,
        4.4,
        lambda r, c: palette[c] if c < 4 else GREY_FILL,
        lambda r, c: f"T{c}" if c < 4 else "",
    )
    ax.text(32, 51.8, "channels → (adjacent in memory)", ha="center", fontsize=9.5, color=INK2)
    ax.text(9, 41.8, "tokens\n(stride D)", ha="right", va="center", fontsize=9.5, color=INK2)
    box(
        ax,
        57,
        33.5,
        40,
        16.5,
        "Thread T$_c$ loops down its column\nand keeps its own min and max.\n"
        "No reduction, no barriers.\nNeighbouring threads read neighbouring\n"
        "addresses, so a SIMD group's loads\nstay together.",
        size=9.8,
    )

    # Values: one SIMD group per group
    ax.text(
        4,
        26,
        "Kernel B, values: one 32-lane SIMD group owns one group",
        fontsize=11.5,
        fontweight="bold",
    )
    grid(
        12,
        5,
        8,
        4,
        5,
        4.4,
        lambda r, c: BLUE if (r == 0 and c < 4) else ("#c9561b" if (r == 0) else GREY_FILL),
        lambda r, c: f"L{c}" if (r == 0 and c < 4) else (f"L{c - 4}" if r == 0 else ""),
    )
    ax.text(32, 23.3, "channels → (adjacent in memory)", ha="center", fontsize=9.5, color=INK2)
    ax.text(9, 13.8, "tokens", ha="right", va="center", fontsize=9.5, color=INK2)
    box(
        ax,
        57,
        5.5,
        40,
        16.5,
        "Lanes split one group between them.\nEach finds a local min and max, then\n"
        "5 simd_shuffle_xor steps (16, 8, 4,\n2, 1) give every lane the group-wide\n"
        "pair. Each lane then rebuilds\nits own element.",
        size=9.8,
    )
    ax.text(
        50,
        1.6,
        "Drawn with 4-element groups; the real kernels use g = 32 "
        "(one lane per element in kernel B). One colour = one group.",
        ha="center",
        fontsize=9.5,
        color=INK2,
    )
    save(fig, "metal-layouts.svg", preview)


# ======================================================================
# Data plots (PNG)
# ======================================================================
def plot_memory(res):
    layers, heads, dim = 36, 8, 128  # Qwen3-8B
    per_token = 2 * layers * heads * dim * 2
    n = np.arange(256, 32769, 256)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    gib = 1024**3
    ax.plot(n, n * per_token / gib, color=INK, lw=2.2, label="fp16 (resident)")
    for b, col in ((4, ORANGE), (2, BLUE)):
        y = [m * per_token / gib / accounted_ratio(int(m), b, 32, 128) for m in n]
        ax.plot(n, y, color=col, lw=2.2, ls="--", label=f"KIVI b={b}, packed estimate")
    for m in (8192, 32768):
        v = m * per_token / gib
        ax.plot([m], [v], "o", color=INK, ms=6)
        ax.annotate(
            f"{v:.2f} GiB",
            (m, v),
            textcoords="offset points",
            xytext=(-8, 6),
            ha="right",
            fontsize=10,
        )
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("KV cache size (GiB)")
    ax.set_title(
        "KV cache growth for a Qwen3-8B-shaped model (36 layers, 8 KV heads, D = 128)",
        loc="left",
        fontsize=11,
    )
    ax.set_xticks([0, 8192, 16384, 24576, 32768])
    ax.legend(loc="upper left")
    ax.text(
        0.99,
        0.02,
        "dashed = what a packed format would need; VeloxQuant does not store it",
        transform=ax.transAxes,
        ha="right",
        fontsize=9,
        color=INK2,
    )
    save(fig, "memory-vs-context.png")


def plot_grid(res):
    ex = res["worked_example"]
    z, s = ex["zero"], ex["scale"]
    levels = [z + i * s for i in range(4)]
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    ax.axhline(0, color="#bdbdbd", lw=1)
    for i, v in enumerate(levels):
        ax.axvline(v, color=GRID, lw=1.4, zorder=0)
        ax.text(v, 0.80, f"code {i}\n{v:.2f}", ha="center", fontsize=10, color=INK2)
    for x, r in zip(ex["group"], ex["recon_from_cache"], strict=True):
        if abs(x - r) > 1e-4:
            ax.annotate(
                "",
                xy=(r, 0.04),
                xytext=(x, 0.38),
                arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.6},
            )
        else:
            ax.plot([x, x], [0.05, 0.36], color=ORANGE, lw=1.2, ls=":")
        ax.plot([x], [0.40], "o", color=BLUE, ms=10, mec=SURFACE, mew=2)
        ax.text(
            x + (0.045 if abs(x - r) > 1e-4 else 0), 0.50, f"{x:+.2f}", ha="center", fontsize=10
        )
        ax.plot([r], [0.0], "s", color=ORANGE, ms=10, mec=SURFACE, mew=2)
    ax.text(-0.47, 0.40, "input", va="center", ha="left", fontsize=10, color=INK2)
    ax.text(-0.47, 0.0, "rebuilt", va="center", ha="left", fontsize=10, color=INK2)
    ax.set_xlim(-0.49, 1.03)
    ax.set_ylim(-0.16, 1.02)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("The 2-bit grid for the group [0.10, 0.90, −0.30, 0.55]", loc="left")
    save(fig, "quantization-grid.png")


def plot_channels(res):
    entry = res["real_kv"][QUALITY_MODEL]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
    for ax, label, col in ((axes[0], "keys", BLUE), (axes[1], "values", ORANGE)):
        rms = np.array(entry[f"{label}_example_channel_rms"])
        rel = rms / np.median(rms)
        ax.bar(np.arange(len(rel)), rel, color=col, width=0.8)
        ax.axhline(1, color=INK, lw=1, ls="--")
        ax.set_title(f"{label}: max / median = {rel.max():.1f}", loc="left")
        ax.set_xlabel("channel index")
    axes[0].set_ylabel("channel RMS ÷ median RMS")
    fig.suptitle(
        f"Per-channel magnitude, Llama-3.2-1B, layer {entry['keys_example_layer']}, head 0 "
        f"({entry['tokens']} tokens)",
        x=0.01,
        ha="left",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, "real-channel-magnitudes.png")


def plot_grouping_error(res):
    syn = next(r for r in res["outlier_synthetic"]["rows"] if r["b"] == 2)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    ax = axes[0]
    vals = [syn["per_channel"], syn["per_token"]]
    bars = ax.bar(["per\nchannel", "per\ntoken"], vals, color=[BLUE, ORANGE], width=0.6)
    ax.bar_label(bars, labels=[f"{v:.3f}" if v < 1 else f"{v:.2f}" for v in vals], padding=2)
    ax.set_title("Synthetic keys\nMSE on normal channels", loc="left", fontsize=10.5)
    ax.set_ylim(0, max(vals) * 1.18)
    for ax, tensor in ((axes[1], "keys"), (axes[2], "values")):
        names, pc, pt = [], [], []
        for model, entry in res["real_kv"].items():
            names.append("Llama-3.2-1B" if "Llama" in model else "Qwen3-4B")
            get = {
                (e["b"], e["tensor"], e["axis"]): e["rel_error_mean"]
                for e in entry["reconstruction"]
            }
            pc.append(get[(2, tensor, "per_channel")])
            pt.append(get[(2, tensor, "per_token")])
        x = np.arange(len(names))
        b1 = ax.bar(x - 0.19, pc, 0.36, color=BLUE, label="per channel")
        b2 = ax.bar(x + 0.19, pt, 0.36, color=ORANGE, label="per token")
        for bars, vals in ((b1, pc), (b2, pt)):
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=2, fontsize=10)
        ax.set_xticks(x, names)
        ax.set_title(f"Real {tensor}\nrelative error", loc="left", fontsize=10.5)
        top = max(
            e["rel_error_mean"]
            for entry in res["real_kv"].values()
            for e in entry["reconstruction"]
            if e["b"] == 2
        )
        ax.set_ylim(0, top * 1.3)
    axes[2].legend(loc="upper right", fontsize=9.5)
    fig.suptitle(
        "Reconstruction error at 2 bits by grouping axis (lower is better)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save(fig, "grouping-error.png")


def plot_frontier(res):
    trace = res["frontier"]["trace"]
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    y = np.arange(len(trace))[::-1]
    for yi, row in zip(y, trace, strict=True):
        q, t = row["frontier"], row["tail"]
        if q:
            ax.barh(yi, q, color=BLUE, height=0.6, edgecolor=SURFACE, linewidth=2)
        ax.barh(yi, t, left=q, color=ORANGE, height=0.6, edgecolor=SURFACE, linewidth=2)
        ax.text(
            row["offset"] + 3,
            yi,
            f"n={row['offset']}:  {q} quantized + {t} fp16",
            va="center",
            fontsize=10,
        )
    ax.set_yticks(y, [r["event"] for r in trace])
    ax.set_xlim(0, 340)
    ax.set_xlabel("tokens in the cache")
    ax.grid(axis="y", visible=False)
    ax.barh(-9, 0, color=BLUE, label="behind the frontier (rounded)")
    ax.barh(-9, 0, color=ORANGE, label="fp16 tail (exact)")
    ax.set_ylim(-0.6, len(trace) - 0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    ax.set_title(
        "The quantization frontier on a real KIVIKVCache (g = 32, R = 128)", loc="left", pad=28
    )
    save(fig, "frontier-trace.png")


def plot_bytes(res):
    m = res["resident_memory"]
    mib = 1024**2
    labels = [
        "fp16 KVCache\nactive memory",
        "KIVIKVCache b=2\nactive memory",
        "KIVIKVCache b=2\npacked estimate",
    ]
    vals = [
        m["fp16_active_bytes"] / mib,
        m["kivi_active_bytes"] / mib,
        m["kivi_accounted_bytes"] / mib,
    ]
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    bars = ax.bar(
        labels,
        vals,
        color=[INK2, BLUE, SURFACE],
        width=0.55,
        edgecolor=[INK2, BLUE, BLUE],
        linewidth=1.8,
    )
    bars[2].set_hatch("///")
    ax.bar_label(bars, labels=[f"{v:.0f} MiB" for v in vals], padding=3)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("MiB")
    ax.grid(axis="x", visible=False)
    ax.set_title(
        f"{m['layers']} layers, {m['kv_heads']} KV heads, D = {m['head_dim']}, "
        f"{m['tokens']} tokens: measured vs. accounted",
        loc="left",
        fontsize=11,
    )
    save(fig, "resident-vs-accounted.png")


def plot_quality(res):
    q = res["quality"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    ax = axes[0]
    for b in (2, 3, 4, 8):
        y = q["teacher_forced"][f"b{b}"]["cos_by_step"]
        ax.plot(range(1, len(y) + 1), y, color=BIT_COLORS[b], lw=2, label=f"b = {b}")
    ax.set_title(
        "Teacher-forced: same input tokens\n(3 real texts, R = 128, mean)",
        loc="left",
        fontsize=10.5,
    )
    ax.set_xlabel("decode step")
    ax.set_ylabel("logit cosine similarity vs fp16")
    ax.legend(loc="lower left", ncol=2)
    ax = axes[1]
    s = q["random_prompt_setup"]["b2"]
    steps = range(1, len(s["free_running_cos"]) + 1)
    ax.plot(steps, s["teacher_forced_cos"], color=BLUE, lw=2, label="teacher-forced")
    ax.plot(steps, s["free_running_cos"], color=ORANGE, lw=2, label="free-running")
    ax.set_title(
        "b = 2, random 64-token prompt, R = 32\n(setup of the repo's audit script)",
        loc="left",
        fontsize=10.5,
    )
    first = s["first_divergent_step"]
    note = "" if first is None else f" (first different token: step {first + 1})"
    ax.set_xlabel("decode step" + note)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    low = min(min(s["free_running_cos"]), 0)
    axes[0].set_ylim(low - 0.03, 1.04)
    fig.tight_layout()
    save(fig, "quality-vs-decode.png")


def plot_ablation(res):
    q = res["quality"]
    base = q["teacher_forced"]["fp16"]["mean_nll"]
    labels = list(q["axis_ablation"]["b2"])
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, b in zip(axes, (2, 4), strict=True):
        vals = [q["axis_ablation"][f"b{b}"][k]["mean_nll"] - base for k in labels]
        cols = [BLUE if "KIVI" in k else "#b9b9b9" for k in labels]
        bars = ax.barh(y, vals, color=cols, height=0.6)
        ax.bar_label(
            bars,
            labels=[f"+{v:.3f}" if v >= 0 else f"{v:.3f}" for v in vals],
            padding=3,
            fontsize=10,
        )
        ax.set_xlim(min(0, min(vals)), max(vals) * 1.25)
        ax.set_title(f"b = {b}", loc="left")
        ax.set_xlabel("extra next-token loss vs fp16 (nats)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    fig.suptitle(
        "Axis ablation on Llama-3.2-1B, teacher-forced (lower is better; "
        "note the different x scales)",
        x=0.01,
        ha="left",
        fontsize=11,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, "axis-ablation.png")


def draw_all(res, preview):
    diagram_pipeline(preview)
    plot_memory(res)
    plot_grid(res)
    diagram_grouping(preview)
    plot_channels(res)
    plot_grouping_error(res)
    plot_frontier(res)
    diagram_metal(preview)
    plot_bytes(res)
    plot_quality(res)
    plot_ablation(res)
    print(f"figures written to {FIG_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plots-only", action="store_true", help="redraw from saved JSON")
    ap.add_argument("--preview-dir", type=Path, help="also write PNG copies of SVG diagrams")
    args = ap.parse_args()
    res = json.loads(RESULTS.read_text()) if args.plots_only else run_measurements()
    draw_all(res, args.preview_dir)


if __name__ == "__main__":
    main()
