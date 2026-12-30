"""Versioned benchmark results and legacy import helpers. No MLX dependency."""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "1.0"
METRICS = (
    "throughput_tokens_per_second",
    "peak_memory_mib",
    "elapsed_seconds",
    "tokens_generated",
    "prompt_tokens",
    "key_compression_ratio",
    "value_compression_ratio",
    "full_kv_compression_ratio",
    "effective_bits_per_element",
    "perplexity",
    "key_reconstruction_mse",
    "value_reconstruction_mse",
)


def metrics(**values):
    unknown = set(values) - set(METRICS)
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")
    return {key: values.get(key) for key in METRICS}


def validate(run):
    if "created_at_utc" not in run or not isinstance(run["created_at_utc"], (str, type(None))):
        raise ValueError("created_at_utc must be a string or null")
    if run.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported schema version")
    for key in ("benchmark", "model", "hardware", "software", "configuration", "dataset"):
        if not isinstance(run.get(key), dict):
            raise ValueError(f"{key} must be an object")
    if not isinstance(run["benchmark"].get("name"), str) or not run["benchmark"]["name"]:
        raise ValueError("benchmark.name must be a nonempty string")
    if "id" not in run["model"] or not isinstance(run["model"]["id"], (str, type(None))):
        raise ValueError("model.id must be a string or null")
    if not isinstance(run.get("results"), list) or not run["results"]:
        raise ValueError("results must be a nonempty list")
    for result in run["results"]:
        if not isinstance(result, dict):
            raise ValueError("Each result must be an object")
        if not isinstance(result.get("name"), str) or not result["name"]:
            raise ValueError("Each result needs a name")
        values = result.get("metrics")
        if not isinstance(values, dict) or set(values) != set(METRICS):
            raise ValueError("Metrics must use the versioned metric names and units")
        for key, value in values.items():
            if value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}: {value!r}")
            if key in ("tokens_generated", "prompt_tokens") and type(value) is not int:
                raise ValueError(f"{key} must be an integer")
            if key.endswith("_ratio") and value == 0:
                raise ValueError(f"{key} must be positive")
    return run


def collect_tokens(steps, eos_ids):
    """Count generated IDs directly, excluding EOS and avoiding text re-tokenization."""
    tokens = []
    for token, _ in steps:
        token = int(token)
        if token in eos_ids:
            break
        tokens.append(token)
    return tokens


def estimated_full_kv_ratio(caches, is_baseline=False):
    """Ratio of accounted fp16 bytes to packed bytes, including KIVI residuals."""
    if is_baseline:
        return 1.0
    original = packed = 0
    for cache in caches:
        if hasattr(cache, "age_tiered_bytes"):
            original += cache.full_seq_bytes
            packed += cache.age_tiered_bytes
        elif all(
            hasattr(cache, attr)
            for attr in (
                "fp16_key_bytes",
                "fp16_value_bytes",
                "compressed_key_bytes",
                "compressed_value_bytes",
                "residual_fp16_bytes",
            )
        ):
            original += cache.fp16_key_bytes + cache.fp16_value_bytes
            packed += (
                cache.compressed_key_bytes
                + cache.compressed_value_bytes
                + cache.residual_fp16_bytes
            )
        else:
            return None
    return original / packed if original > 0 and packed > 0 else None


def estimated_split_kv_ratios(caches):
    """KIVI accounts equal-sized fp16 residual keys and values."""
    key_original = value_original = key_packed = value_packed = 0
    if not caches:
        return None, None
    for cache in caches:
        if not all(
            hasattr(cache, attr)
            for attr in (
                "fp16_key_bytes",
                "fp16_value_bytes",
                "compressed_key_bytes",
                "compressed_value_bytes",
                "residual_fp16_bytes",
            )
        ):
            return None, None
        residual = cache.residual_fp16_bytes / 2
        key_original += cache.fp16_key_bytes
        value_original += cache.fp16_value_bytes
        key_packed += cache.compressed_key_bytes + residual
        value_packed += cache.compressed_value_bytes + residual
    return (
        key_original / key_packed if key_original > 0 and key_packed > 0 else None,
        value_original / value_packed if value_original > 0 and value_packed > 0 else None,
    )


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def new_run(benchmark, model, hardware, software, configuration, dataset, results):
    return validate(
        {
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": {"name": benchmark},
            "model": {"id": model},
            "hardware": hardware,
            "software": software,
            "configuration": configuration,
            "dataset": dataset,
            "results": results,
        }
    )


def load_results(path):
    """Read v1 or the historical age-tiered format without rewriting its source."""
    data = json.loads(Path(path).read_text())
    if "schema_version" in data:
        return validate(data)
    if not isinstance(data.get("results"), list) or "age_recent_boundary" not in data:
        raise ValueError("Unrecognized legacy result format")
    rows = []
    for row in data["results"]:
        rows.append(
            {
                "name": row["name"],
                "metrics": metrics(
                    throughput_tokens_per_second=row.get("throughput_tok_s"),
                    peak_memory_mib=row.get("peak_mb"),
                    elapsed_seconds=row.get("elapsed_s"),
                    tokens_generated=row.get("tokens_generated"),
                    prompt_tokens=data.get("prompt_tokens"),
                    full_kv_compression_ratio=row.get("full_kv_compression"),
                    effective_bits_per_element=(
                        16 / row["full_kv_compression"]
                        if row.get("full_kv_compression", 0) and row["full_kv_compression"] > 0
                        else None
                    ),
                    perplexity=row.get("perplexity"),
                    key_reconstruction_mse=row.get("attention_reconstruction_mse"),
                ),
                "sample_output": row.get("sample_output"),
                "legacy_avg_bits_estimate": row.get("avg_bits_estimate"),
            }
        )
    return validate(
        {
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": None,
            "benchmark": {"name": "age_tiered"},
            "model": {"id": data.get("model")},
            "hardware": data.get("hardware") or {},
            "software": {},
            "configuration": {
                k: data.get(k)
                for k in (
                    "max_tokens",
                    "ppl_tokens",
                    "group_size",
                    "age_recent_boundary",
                    "age_mid_boundary",
                )
            },
            "dataset": {"prompt_excerpt": data.get("prompt"), "prompt_sha256": None},
            "provenance": {
                "source_format": "legacy_age_tiered",
                "source_path": str(path),
                "notes": [
                    "Legacy token counts were obtained by re-tokenizing output text.",
                    "Legacy avg_bits_estimate may be nominal or estimated from the first layer; effective bits here are derived from the reported full KV ratio.",
                    "Legacy full KV compression is a storage estimate.",
                ],
            },
            "results": rows,
        }
    )


def write_results(run, path=None, root="benchmarks/results"):
    """Write exclusively so an existing run is never overwritten."""
    validate(run)
    if path is None:

        def slug(value):
            return re.sub(r"[^a-zA-Z0-9._-]+", "-", value or "").strip(".-") or "unknown"

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = (
            Path(root)
            / slug(run["benchmark"]["name"])
            / slug(run["model"]["id"])
            / f"{stamp}-{uuid.uuid4().hex[:8]}.json"
        )
    path = Path(path)
    payload = json.dumps(run, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(payload)
    return path


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Inspect or convert age-tiered benchmark results")
    parser.add_argument("source", help="Versioned or legacy age-tiered JSON")
    parser.add_argument("--output", help="Write a versioned copy to a new path")
    args = parser.parse_args()
    run = load_results(args.source)
    if args.output:
        print(write_results(run, path=args.output))
    else:
        print(json.dumps(run, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
