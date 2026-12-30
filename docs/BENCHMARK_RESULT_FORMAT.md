# Benchmark result format

The age-tiered benchmark writes version 1.0 JSON. Other benchmarks retain their
existing formats. The [JSON Schema](../benchmarks/schema/result-v1.json) describes
the shared envelope and metric names. The Python validator also rejects nonfinite
numbers and negative measurements. Missing measurements are `null`.

## Run locally

On an Apple Silicon machine with the project and its MLX dependencies installed,
run from the repository root

```bash
python benchmark_scripts/benchmark_age_tiered.py \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --max-tokens 40 --ppl-tokens 512 \
  --age-recent-boundary 32 --age-mid-boundary 256
```

Results go to `benchmarks/results/age_tiered/<model>/<run-id>.json`.
The model ID is converted to a filesystem-safe directory name. Each run gets a
unique name. Use `--output path/to/new.json` to choose a destination. Existing
files are never overwritten. Check available disk space before downloading a model.

## Envelope and metrics

- `schema_version` identifies the format. `created_at_utc` records the time
  the result was assembled. It is null for imported historical results.
- `benchmark` and `model` identify the benchmark and model.
- `hardware`, `software` and `configuration` describe the available environment
  and parameters. The Git commit identifies the checked-out revision and may
  differ from uncommitted code.
- `dataset` identifies the prompt and its SHA-256 hash. The hash covers the
  UTF-8 prompt text. An imported truncated excerpt cannot establish the hash.
- `results` contains one named configuration and its metrics per entry.

| Metric | Meaning |
| --- | --- |
| `throughput_tokens_per_second` | Generated token IDs excluding EOS divided by elapsed generation time, including prefill. |
| `peak_memory_mib` | MLX peak allocation during generation, divided by 2²⁰. Includes model allocations and is not KV-only memory. |
| `elapsed_seconds` | Wall-clock generation time, including prefill and excluding text decoding. |
| `tokens_generated`, `prompt_tokens` | Counts of token IDs, excluding generated EOS. |
| `key_compression_ratio`, `value_compression_ratio` | Separate estimated fp16-to-packed byte ratios for KIVI, splitting its equal-sized K/V residual. Age-tiered leaves these null. |
| `full_kv_compression_ratio` | Accounted fp16 K+V bytes divided by estimated packed K+V bytes. Higher means a smaller estimated representation. |
| `effective_bits_per_element` | 16 divided by the full KV ratio, using the fp16 baseline as the reference. |
| `perplexity` | Exponentiated mean next-token negative log likelihood with the cache enabled. Lower is better for the same token sequence. |
| `key_reconstruction_mse` | Mean of layer-wise key MSE against the uncompressed cache at matched positions. |
| `value_reconstruction_mse` | Value MSE when measured. The age-tiered script leaves this null. |

Age-tiered storage accounting uses packed bit widths and excludes quantizer
metadata and live raw/dequantized buffers. KIVI accounting includes its
per-group scale/zero estimates and fp16 residual. Neither ratio establishes
resident memory savings. The age-tiered implementation retains raw and
dequantized arrays for inference. MLX peak allocation is a separate measurement.

Perplexity and reconstruction use the first `ppl_tokens` of the same prompt.
A single run has no warmup or repetitions. Timing varies with system load and
thermal state. Compare runs with matching models, prompts, settings and hardware,
and repeat measurements before drawing conclusions.

## Example

Illustrative values only, abbreviated for readability

```json
{
  "schema_version": "1.0",
  "benchmark": {"name": "age_tiered"},
  "model": {"id": "example/model"},
  "results": [{
    "name": "example",
    "metrics": {
      "full_kv_compression_ratio": 4.0,
      "effective_bits_per_element": 4.0,
      "value_reconstruction_mse": null
    }
  }]
}
```

A complete file also contains the environment, configuration, timestamp and
remaining metric fields shown in the schema.

## Inspect and compare

The reader supports version 1.0 and the historical age-tiered format. It preserves
legacy token counts and records their re-tokenization limitation. Historical
`attention_reconstruction_mse` maps to key MSE. The original average-bit estimate
is retained separately because it may represent nominal bits or one layer.
Historical results are never rewritten automatically.

```bash
python -m benchmark_scripts.result_format age_tiered_benchmark_results.json
python -m benchmark_scripts.result_format age_tiered_benchmark_results.json \
  --output benchmarks/results/age_tiered/legacy-import.json
```

To compare two files in Python

```python
from benchmark_scripts.result_format import load_results

for path in ["first.json", "second.json"]:
    run = load_results(path)
    print(path, run["model"]["id"], run["configuration"])
    for row in run["results"]:
        print(
            row["name"],
            row["metrics"]["perplexity"],
            row["metrics"]["throughput_tokens_per_second"],
        )
```

The original root JSON and other public dataset paths remain available to
existing consumers. Other legacy formats need their own adapters before they
can be read by this utility.
