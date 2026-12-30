"""Portable tests for benchmark serialization and legacy conversion."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from benchmark_scripts.result_format import (
    collect_tokens,
    estimated_full_kv_ratio,
    estimated_split_kv_ratios,
    load_results,
    metrics,
    new_run,
    prompt_hash,
    validate,
    write_results,
)


def example():
    return new_run(
        "age_tiered",
        "org/model",
        {},
        {},
        {},
        {},
        [{"name": "baseline", "metrics": metrics(throughput_tokens_per_second=2.0)}],
    )


class ResultFormatTests(unittest.TestCase):
    def test_round_trip_and_unique_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            first = write_results(example(), root=directory)
            second = write_results(example(), root=directory)
            self.assertNotEqual(first, second)
            self.assertEqual(
                load_results(first)["results"][0]["metrics"]["throughput_tokens_per_second"], 2
            )
            with self.assertRaises(FileExistsError):
                write_results(example(), path=first)

    def test_validation(self):
        for bad in (-1, math.nan, math.inf, True, "12"):
            run = example()
            run["results"][0]["metrics"]["peak_memory_mib"] = bad
            with self.assertRaises(ValueError):
                validate(run)
        run = example()
        run["results"][0]["metrics"]["peak_memory_mb"] = 2
        with self.assertRaises(ValueError):
            validate(run)
        with self.assertRaises(ValueError):
            metrics(unknown_units=2)
        self.assertIsNone(metrics()["value_reconstruction_mse"])

    def test_legacy_age_tiered(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(
                json.dumps(
                    {
                        "model": "org/model",
                        "age_recent_boundary": 32,
                        "prompt_tokens": 123,
                        "results": [
                            {
                                "name": "tiered",
                                "full_kv_compression": 4,
                                "avg_bits_estimate": 2,
                                "attention_reconstruction_mse": 0.5,
                                "tokens_generated": 41,
                            }
                        ],
                    }
                )
            )
            run = load_results(path)
            row = run["results"][0]
            self.assertEqual(row["metrics"]["effective_bits_per_element"], 4)
            self.assertEqual(row["legacy_avg_bits_estimate"], 2)
            self.assertEqual(row["metrics"]["tokens_generated"], 41)
            self.assertIsNone(row["metrics"]["value_reconstruction_mse"])
            self.assertIsNone(run["created_at_utc"])

    def test_accounting(self):
        age = SimpleNamespace(full_seq_bytes=160, age_tiered_bytes=40)
        kivi = SimpleNamespace(
            fp16_key_bytes=80,
            fp16_value_bytes=80,
            compressed_key_bytes=10,
            compressed_value_bytes=10,
            residual_fp16_bytes=20,
        )
        self.assertEqual(estimated_full_kv_ratio([age, kivi]), 4)
        self.assertEqual(estimated_split_kv_ratios([kivi]), (4, 4))
        self.assertEqual(estimated_split_kv_ratios([age]), (None, None))
        self.assertIsNone(estimated_full_kv_ratio([object()]))
        self.assertIsNone(estimated_full_kv_ratio([]))
        self.assertEqual(estimated_full_kv_ratio([], True), 1)

    def test_token_ids_and_hash(self):
        steps = [(10, None), (11, None), (99, None), (12, None)]
        self.assertEqual(collect_tokens(steps, {99}), [10, 11])
        self.assertEqual(prompt_hash("abc"), prompt_hash("abc"))
        self.assertNotEqual(prompt_hash("abc"), prompt_hash("abd"))


if __name__ == "__main__":
    unittest.main()
