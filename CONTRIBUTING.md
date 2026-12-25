# Contributing to VeloxQuant-MLX

Thanks for your interest in contributing. VeloxQuant-MLX is a KV-cache
quantization library for `mlx_lm` on Apple Silicon, and contributions of all
kinds are welcome: bug reports, new quantization methods, benchmarks on
additional models, documentation, and performance work.

## Your first contribution

1. Read [the code of conduct](CODE_OF_CONDUCT.md) and
   [governance](GOVERNANCE.md).
2. Pick a documentation improvement or an issue that interests you. Ask in the
   issue if you would like to work on it or need help getting started.
3. Fork the repository, create a branch, and make your change.
4. Run the checks relevant to your change and open a pull request. Describe
   what changed, how you checked it, and any checks you could not run.
5. The maintainer reviews the PR and may request changes. You can update the
   same branch to respond to feedback. Review time depends on availability.

Documentation, issue triage, and review are welcome contributions. You can
participate in these without owning an Apple Silicon Mac.

For Google Summer of Code planning, see the
[2027 ideas draft](docs/GSOC_2027_IDEAS.md) and [mentoring notes](docs/MENTORING.md).

If you're planning a substantial research or implementation contribution
(a new compression method, a nontrivial correctness fix, cross-hardware
benchmark infrastructure) and care how that translates into acknowledgement
or authorship down the line, see
[GOVERNANCE.md's Authorship & Acknowledgement Policy](GOVERNANCE.md#authorship--acknowledgement-policy)
before you start.

## Issue-first workflow

For anything beyond a tiny typo fix, **open an issue first** using one of the
templates under `.github/ISSUE_TEMPLATE/`:

| Template | Use when |
| --- | --- |
| Bug report | Something is broken or incorrect |
| Feature request | New API, method, or capability |
| Validation run | Recording a reproducible comparison |

Then create a feature branch and open a PR that references the issue
(`Closes #N`). This keeps discussion searchable and reviewable.

### Suggested labels

Maintainers may apply these labels (create them in the GitHub UI as needed):

- `bug`, `enhancement`, `docs`, `validation`, `metal`, `good first issue`
- `method:*` for work tied to a specific algorithm (e.g. `method:rvq`)

Issues and pull requests currently serve as the project’s planning tools.

## Reporting bugs and requesting features

Please open an issue at
<https://github.com/rajveer43/VeloxQuant-MLX/issues>. Prefer the issue
templates. For bugs, include:

- your hardware (chip + RAM) and macOS version,
- `python`, `mlx`, and `mlx_lm` versions,
- the model id you were running,
- a minimal snippet that reproduces the problem, and
- the full error output.

## Accounting vs resident memory

Every compression or memory claim in an issue or PR must say which metric
was measured:

1. **Key-byte accounting** — `fp16_key_bytes / compressed_key_bytes` on the
   cache objects. This is what many benches print as `key_x`. It reflects
   packed-format size, not necessarily process RSS.
2. **Full-KV accounting** — keys + values (+ residual fp16 windows when the
   method keeps them).
3. **MLX peak memory** — `mx.get_peak_memory()` (weights, activations, and
   temporary tensors dominate at short context).
4. **Resident / OS RSS** — Activity Monitor or `ps` RSS. Use long contexts
   before claiming the user will see large RAM savings.

Default **RVQ** and **VecInfer** paths quantize then dequantize into the
parent `mlx_lm` fp16 `KVCache`. Headline ratios such as 7.5× or 16× are
**key accounting** unless a packed or fused storage path is active and
measured. Do not describe accounting ratios as resident RAM savings.

We do not merge number claims that lack a reproducible script and a
committed `results.json` (see Submitting changes).

## Getting set up

Requires Apple Silicon (M1 or later), Python ≥ 3.10, and MLX ≥ 0.18.

```bash
git clone https://github.com/rajveer43/VeloxQuant-MLX
cd VeloxQuant-MLX
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

`.[dev]` installs everything needed to write code and run the test/lint/type
suites (pytest, ruff, mypy, pre-commit). There is a separate `.[release]`
extra (build, twine, python-semantic-release, GitPython) used only by the
release workflow -- you will not need it for ordinary contributions.

Fork first if you do not have write access, then add
`upstream` pointing at `rajveer43/VeloxQuant-MLX`.

## Documentation layout

Three separate places hold docs, each for a different purpose:

- [`docs/`](docs/) -- research findings, benchmark write-ups, and design/architecture
  notes. Hand-written, not built into a site.
- [`docs-site/`](docs-site/) -- the user-facing guide at
  [veloxquant.dev](https://veloxquant.dev/) (Docusaurus): installation, quickstart,
  the algorithm overview, and per-feature guides. Hand-written.
- [`docs_sphinx/`](docs_sphinx/) -- the API reference published on Read the Docs,
  generated from `veloxquant_mlx`'s docstrings via Sphinx autodoc. Don't hand-write
  content here beyond `index.md`/`quickstart.md`/`changelog.md` -- to change what
  appears for a class or function, edit its docstring in `veloxquant_mlx/` and
  rebuild:

  ```bash
  pip install -e ".[docs]"
  sphinx-build -b html docs_sphinx docs_sphinx/_build/html
  ```

## Code style (pre-commit)

Python code is formatted and linted with [Ruff](https://docs.astral.sh/ruff/)
(config in `pyproject.toml`). Install the git hook once after setting up your
virtualenv:

```bash
pre-commit install
```

This runs `ruff format` and `ruff check --fix` on staged files before every
commit. To run it manually against the whole repo (e.g. before opening a
PR):

```bash
pre-commit run --all-files
```

## Typing status

Static typing is enforced in two lanes (`.github/workflows/lint.yml`):

- **`mypy` (whole package)** — reporting-only (`continue-on-error: true`).
  It carries a real backlog of ~343 errors across the shipped source, tracked
  in #438. A PR that adds new errors here gets no failing CI check, only a
  visible (but non-blocking) red job.
- **`mypy-strict-modules`** — blocking. Scoped to a strictness ladder of
  modules that are verified clean and pinned in `[[tool.mypy.overrides]]` in
  `pyproject.toml`:
  - `veloxquant_mlx/core/abstractions.py`
  - `veloxquant_mlx/memory/block_pool.py`
  - `veloxquant_mlx/cache/options.py`
  - `veloxquant_mlx/cache/registry.py`

  This list is expected to **grow**, not stay frozen at four files — it is
  the active plan for shrinking the #438 backlog, not an abandoned pilot.

**To promote a module onto the ladder:**

1. Run it (with `--follow-imports=silent`, to avoid pulling in the rest of
   the still-untyped codebase) under the flags in the override block:
   `disallow_untyped_defs`, `disallow_incomplete_defs`, `no_implicit_optional`.
2. Fix its errors until it's clean under those flags.
3. Add the module's dotted path to **both** places, which must stay in
   sync — nothing enforces this automatically:
   - the `module = [...]` list in `[[tool.mypy.overrides]]` in `pyproject.toml`
   - the module list in the `mypy-strict-modules` job's run command in
     `.github/workflows/lint.yml`

`cache/base.py` is the next candidate noted in `pyproject.toml` (10 errors,
all missing annotations rather than real type errors).

## Running the tests

```bash
python -m pytest veloxquant_mlx/tests -q
```

New code should come with tests that mirror the existing conventions in
`veloxquant_mlx/tests/` (shape/dtype preservation, reconstruction-quality
bounds on seeded synthetic data, and for any Metal kernel a parity test
against the pure-MLX path). Seed all randomness: determinism is treated as a
correctness requirement.

End-to-end `mlx_lm` generation benches require Apple Silicon and are run
locally.

All tests live under `veloxquant_mlx/tests/`. Most need Apple Silicon (MLX);
the pure-Python, MLX-free ones live in `veloxquant_mlx/tests/non_metal/` and
also run on plain Linux CI. See
[`docs/CI_AND_TESTING.md`](docs/CI_AND_TESTING.md#the-non_metal-subdirectory)
for why that subdirectory is special and which place a new test belongs in.

### Without Apple Silicon

The non-Metal CI job runs a limited set of tests on Linux. In a separate
Python environment with `pytest` installed, run

```bash
python -m pytest veloxquant_mlx/tests/non_metal/ -q \
  --confcutdir=veloxquant_mlx/tests/non_metal \
  --noconftest --import-mode=importlib -c /dev/null -o addopts=
```

The full MLX suite requires Apple Silicon. If you cannot run it locally,
describe that in your PR and use the macOS CI results for feedback. For
docs-only changes, check the links and examples you touched.

## Submitting changes

1. Open or reference an issue for non-trivial work.
2. Fork (if needed) and create a feature branch
   (`chore/...`, `docs/...`, `feat/...`, `fix/...`).
3. Make your change with accompanying tests and documentation.
4. Run the applicable checks locally where possible. If Apple Silicon is
   unavailable, note which checks need macOS CI.
5. Open a pull request describing the change and, for any performance or
   compression claim, the committed `results.json` it traces to. We do not
   merge numbers that are not reproducible from a script in the repository.

## AI-assisted contributions

AI coding assistants are fine to use. The rules are the same as for any other
contribution:

- **Disclose substantial assistance** in the PR description (for example "the
  first draft of the tests was written with an AI assistant"). Spell-checking
  or autocomplete does not need a note.
- **You are accountable for what you submit.** Read and understand every line,
  run the tests yourself, and be ready to explain and revise it in review. A
  PR that the author cannot explain may be closed.
- **You are responsible for licensing.** Only submit code you have the right to
  contribute under this project's MIT license, including anything an assistant
  generated.
- **The number-claims rule applies equally.** Compression, speed and memory
  figures need a reproducible script and a committed `results.json`, whether a
  person or a tool wrote the text. Do not paste figures that an assistant
  produced from memory.

## Adding a new quantization method

A new method typically consists of:

- a `Quantizer` subclass in `veloxquant_mlx/quantizers/`, registered with
  `QuantizerRegistry`,
- an `mlx_lm`-compatible cache wrapper in `veloxquant_mlx/cache/` with byte
  accounting,
- wiring into `KVCacheConfig` / `KVCacheFactory`,
- tests, and
- a benchmark script emitting `figures/<method>/<model>/results.json`.

See [CITATIONS.md](CITATIONS.md) for examples of method provenance and
adaptation notes. Discuss a new method's scope and expected validation in an
issue before implementation.

## Commit conventions

This repo uses [Conventional Commits](https://www.conventionalcommits.org/)
and version numbers are bumped automatically from commit messages, once a
week (see [Releases](#releases) and `.github/workflows/release.yml`) — so the
prefix you use has a real effect, not just a style preference. Merging a PR
does not publish a release by itself.

Every commit (or, if a PR is squash-merged, the squash-merge title) must
start with one of:

| Prefix | Effect | Example |
| --- | --- | --- |
| `feat(scope): ...` | Minor version bump | `feat(kitty): dynamic channel-wise mixed-precision` |
| `fix(scope): ...` | Patch version bump | `fix(cache): bounds-check fraction configs` |
| `feat!: ...` or a `BREAKING CHANGE:` footer | Major version bump | `feat!: rename KVCacheConfig.bits to bit_width_inlier` |
| `docs: ...`, `chore: ...`, `test: ...`, `refactor: ...` | No version bump | `docs: fix broken link in README` |

`scope` is optional but encouraged — use the method name (`kitty`, `xquant`,
`cache`, `metal`, `docs-site`, …) so the changelog groups related changes.
A commit-lint check runs on every PR (`.github/workflows/commitlint.yml`)
and will fail the PR if no commit matches this pattern.

Reference the relevant issue number when one exists (`Closes #12`). Avoid
commits that mix unrelated changes — each commit/PR should map to one
semver-meaningful change so the automated changelog entry stays accurate.

**`landing/` changes are not package releases.** The commit parser looks
only at the `feat`/`fix`/`perf` prefix, not at which files changed, so
`feat(landing): ...` or `fix(landing): ...` still bumps `VeloxQuant-MLX`'s
version and republishes to PyPI even though nothing in `veloxquant_mlx/`
changed. Use `chore(landing): ...` or `docs(landing): ...` for landing-page
work instead — both are recognized types with no version effect. (The
weekly release also skips when nothing under `veloxquant_mlx/` or
`pyproject.toml` changed since the last tag, as a second line of defense, but
the commit type should still be correct.)

## Releases

This is the single authoritative description of the release process; other
documents link here. Releases are tagged on `master` by
`.github/workflows/release.yml`, and merging a PR does not publish anything on
its own.

`VeloxQuant-MLX` is released **once a week, on Sunday at 10:00 IST (04:30
UTC)**, from whatever has been merged to `master`. The **merge cutoff is
Saturday 18:00 IST** (12:30 UTC): get PRs merged before it to make that
week's release; later merges are flagged in the release run and normally wait
for the next one. The release workflow reads every commit
since the last tag, takes the highest bump among them (a week with three
`fix:` and one `feat:` is one minor release), and publishes a single CHANGELOG
section, GitHub Release, and TestPyPI → PyPI upload. A week with no releasable
or no package-affecting commits ends green with no tag and no upload.

- **Preview a release:** Actions → *release* → *Run workflow* with
  `dry_run` ticked. It prints the next version and release notes in the run
  summary and does not tag or publish.
- **Failed run:** re-run the workflow. If the tag was pushed but the upload
  to PyPI failed, the re-run publishes that tag; it never tags or uploads a
  version twice.
- **Hotfix:** a maintainer can run the same workflow with `dry_run` unticked
  to release immediately. Use this for security fixes and regressions in the
  latest release, not for routine `fix:` commits, which wait for Sunday.
- **Credit:** each GitHub Release lists the CHANGELOG section first, then
  GitHub's generated "What's Changed" list, which names the author of every
  merged PR (bots are filtered out by `.github/release.yml`) and a "New
  Contributors" section for first-time authors. The standing record of who has
  contributed is [CONTRIBUTORS.md](CONTRIBUTORS.md); a merged non-trivial PR is
  added there as described in
  [GOVERNANCE.md](GOVERNANCE.md#authorship--acknowledgement-policy).
  `CHANGELOG.md` and `RELEASE_NOTES.md` themselves do not carry names.

## Code of conduct

Please be respectful and constructive. We follow the
[Contributor Covenant v2.1](CODE_OF_CONDUCT.md).
