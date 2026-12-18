from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ["benchmark_scripts", "blogs", "docs", "docs-site"]
SCAN_SUFFIXES = {".md", ".mdx", ".py"}


def test_docs_and_benchmarks_use_prompt_cache_kwarg():
    # mlx_lm.generate / stream_generate take prompt_cache=, not kv_cache=.
    offenders = []
    for directory in SCAN_DIRS:
        for path in sorted((ROOT / directory).rglob("*")):
            if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
                continue
            if "node_modules" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), 1):
                if "kv_cache=" in line:
                    offenders.append(f"{path.relative_to(ROOT)}:{lineno}")
    assert not offenders, (
        "kv_cache= is not an mlx_lm.generate argument; use prompt_cache=. "
        f"Offending lines: {offenders}"
    )


if __name__ == "__main__":
    test_docs_and_benchmarks_use_prompt_cache_kwarg()
    print("passed")
