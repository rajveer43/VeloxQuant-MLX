# CI and testing policy

VeloxQuant-MLX targets **Apple Silicon** (M1+). End-to-end `mlx_lm`
generation and Metal kernel parity tests need a real Mac GPU.

## One test tree, with a `non_metal/` subdirectory

All tests live under `veloxquant_mlx/tests/`. It is run two ways:

| Selection | Suite | Runner | Run via |
| --- | --- | --- | --- |
| `veloxquant_mlx/tests/` (everything) | Main suite, MLX-dependent | `macos-15` (Apple Silicon) | `pytest` (`testpaths` in `pyproject.toml`); on every push/PR to `master` via `.github/workflows/mlx-tests.yml`, and again as a release gate in `release.yml` |
| `veloxquant_mlx/tests/non_metal/` (subset) | Pure-Python, MLX-free tests | `ubuntu-latest` | `.github/workflows/non-metal-unit.yml` |

On a Mac the plain `pytest` run includes `non_metal/` too; the Linux job runs
only that subdirectory.

### The `non_metal/` subdirectory

Collecting anything under `veloxquant_mlx/` normally triggers
`veloxquant_mlx/__init__.py`, which imports `mlx`. `mlx` only installs/runs on
Apple Silicon, so an ordinary test file under `veloxquant_mlx/tests/` needs the
expensive `macos-15` runner just to be *collected*, even if it never touches
MLX. `non_metal/` is set up so that does not happen. Three things make it work,
and **all three are load-bearing**:

1. **No `__init__.py` in `non_metal/`.** Its parents (`veloxquant_mlx/tests/`,
   `veloxquant_mlx/`) do have one. A directory without `__init__.py` is not a
   package, so pytest does not try to import the test files through the
   package. `test_non_metal_isolation.py` fails if one is added.
2. **Tests load the module under test by file path**, via
   `importlib.util.spec_from_file_location`, not `from veloxquant_mlx... import`.
   Follow `test_mac_recommender.py`.
3. **The Linux job passes `--confcutdir=veloxquant_mlx/tests/non_metal`.**
   Since pytest 8, every ancestor directory that has an `__init__.py` becomes a
   `Package` node whose setup *imports* that `__init__.py`. Without
   `--confcutdir`, pytest walks up from `non_metal/` into `veloxquant_mlx/` and
   imports `veloxquant_mlx/__init__.py` (and so `mlx`) at test setup, and every
   test errors. The job also passes `--noconftest --import-mode=importlib -c
   /dev/null -o addopts=` so it ignores the project's own pytest config.

If your module needs a stand-in for a `veloxquant_mlx` parent package (so a
`from veloxquant_mlx.x.y import z` inside it resolves), restore every
`sys.modules` entry you touched to its **prior state** once the module has
finished loading (see `test_block_pool.py`):

- Leaving a stand-in behind shadows the real package for every other file
  collected afterward -- #425 was a fake, submodule-less `veloxquant_mlx`
  leaking past its own file and breaking `test_mac_recommender.py`.
- Simply *deleting* an entry is also wrong now that this directory is collected
  in the same session as the real package on macOS: it orphans the real module
  and a later import makes a second copy, so two distinct exception classes
  exist and `pytest.raises` stops matching.

To reproduce the Linux job on a Mac (which has `mlx`), put a `sitecustomize.py`
on `PYTHONPATH` that makes `import mlx` raise `ImportError` (a `sys.meta_path`
finder whose `find_spec` raises for names `mlx` / `mlx.*`), then run the same
command as the workflow:

```bash
PYTHONPATH=/path/to/dir/with/sitecustomize python -m pytest veloxquant_mlx/tests/non_metal/ -q \
  --confcutdir=veloxquant_mlx/tests/non_metal \
  --noconftest --import-mode=importlib -c /dev/null -o addopts=
```

**When adding a new test, choose based on the module under test, not the
test's own content:**

- If the module you're testing imports `mlx` (directly or transitively,
  including anything under `veloxquant_mlx/` that isn't leaf-level pure
  Python) → put it in the matching topical subdirectory of `veloxquant_mlx/tests/`.
- If the module is genuinely pure Python with **no** MLX dependency (a CLI
  tool, config parser, recommender, etc.) → put it in `veloxquant_mlx/tests/non_metal/`
  (or add one there as well) so it also gets cheap Linux coverage, following the
  loading pattern above. Do **not** add an `__init__.py` there.
- Test file basenames in `non_metal/` need not be unique against the rest of
  the tree (e.g. `memory/test_block_pool.py` and `non_metal/test_block_pool.py`
  coexist), because `non_metal/` is not a package.
- A `non_metal/` test that reads repo-checkout-only files (`landing/`, `docs/`)
  must skip when they are absent: the sdist ships `veloxquant_mlx/tests/` but
  not those directories.

## What should run where

| Suite | Where | Notes |
| --- | --- | --- |
| Pure Python unit tests (no Metal) | Linux CI (`non-metal-unit.yml`) or macOS CI | Examples: `veloxquant_mlx/tests/non_metal/test_mac_recommender.py`, `veloxquant_mlx/tests/non_metal/test_block_pool.py`, many quantizer math tests under `veloxquant_mlx/tests/` |
| Metal parity / kernel tests (correctness) | GitHub-hosted `macos-15` (via `mlx-tests.yml`, every PR) or any real Apple Silicon | Validated in issue #395: hosted runners expose a genuine, correct — if paravirtualized — Metal device. Selectable via `pytest -m metal` / `-m "not metal"`. |
| Metal kernel **performance**/timing numbers | Real Apple Silicon only, never hosted runners | The hosted runner's device reports as `"Apple Paravirtual device"` with a synthetic `memory_size`; its timing characteristics are unknown and not assumed representative. See `docs/BENCHMARK_INFRASTRUCTURE_FEASIBILITY.md` Lane B. |
| End-to-end generation benches | Local macOS / dedicated bare-metal | Scripts under `benchmark_scripts/` and `scripts/validate_kv_memory.py` |

## Guidance for contributors

1. Always run `python -m pytest veloxquant_mlx/tests -q` on a Mac before a PR
   that touches caches, Metal, or generation paths.
2. Number claims need a reproducible script + committed `results.json`
   (see CONTRIBUTING).
3. Do not assume GitHub-hosted Linux runners can execute Metal kernels.

## The `metal` marker

Tests that need a real Metal device carry both a module-level
`pytest.mark.metal` marker and the pre-existing
`pytest.mark.skipif(not metal_available(), ...)`. Keep both: the marker lets
CI *select* (`-m metal`) or *deselect* (`-m "not metal"`) this subset
explicitly (e.g. to isolate a hosted-runner correctness job from a
bare-metal performance job), while the `skipif` still makes the test suite
self-skip correctly on a real machine that genuinely lacks Metal (older
Intel Mac, CI misconfiguration) even if nobody passed `-m`. Registered in
`pyproject.toml`'s `[tool.pytest.ini_options] markers`.

Do not mark a test `metal` if it specifically tests the *absence* of Metal
(e.g. `test_use_metal_kernels_true_without_metal_raises` in
`test_qfilters_cache.py`) — it should keep its own `skipif(metal_available(), ...)`
guard and no `metal` marker, so `-m metal` never selects it.

## Coverage

`mlx-tests.yml` measures coverage on one matrix leg only (Python 3.12) and
gates it — `fail_under = 80` in `[tool.coverage.report]` (`pyproject.toml`).
The other four legs (3.10, 3.11, 3.13, 3.14) still run the plain suite for
correctness; only 3.12 pays the instrumentation cost, since coverage doesn't
vary by interpreter version and running it five times would report the same
number five times for no extra signal.

The measured number excludes test files themselves
(`omit = ["veloxquant_mlx/tests/*"]`) — otherwise pytest merely collecting and
executing a test body counts as "covering" its own lines, which describes
nothing about the library. 80% is the actual measured source-only figure at
the time the gate was added (81.5%, #437), rounded down to a floor that
blocks regression without demanding new tests just to land it.

`veloxquant_mlx/tests/non_metal/` is **not** covered by the Linux job's coverage (it is, incidentally, part of the macOS run). It runs on `ubuntu-latest`
with MLX not installed and deliberately never imports `veloxquant_mlx` at all
(see above) — coverage there would either be permanently near-zero or require
combining two runners' worth of instrumentation for a number nobody would
act on differently. If you need to check current coverage locally:

```bash
python -m pytest veloxquant_mlx/tests -q --cov=veloxquant_mlx --cov-report=term-missing
```

## Suggested follow-up CI (not required for Phase 1)

- Keep release publishing (PyPI) separate from e2e benches.
