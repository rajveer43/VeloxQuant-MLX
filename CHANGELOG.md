# Changelog

All notable changes to **VeloxQuant-MLX** are documented here. For a terse,
one-line-per-entry summary instead, see [RELEASE_NOTES.md](RELEASE_NOTES.md)
(generated from this file via `scripts/generate_release_notes.py`).

## [Unreleased]

### Changed

**GitHub Releases now name contributors** — the release workflow passes
`--generate-notes` to `gh release create`, so each Release page shows GitHub's
"What's Changed" list (PR title, author and link) and a "New Contributors"
section after the CHANGELOG body. `.github/release.yml` filters out dependabot
and github-actions. `CHANGELOG.md` and `RELEASE_NOTES.md` are unchanged in
format. `CONTRIBUTORS.md` now also lists the seven outside contributors whose PRs
were merged before this change. See `CONTRIBUTING.md#releases`.

**All tests now live under `veloxquant_mlx/tests/`** — the repo-root
`tests/non_metal/` directory moved to `veloxquant_mlx/tests/non_metal/` so there
is a single test tree. The directory deliberately has no `__init__.py`, and the
`non-metal-unit` workflow now passes `--confcutdir=veloxquant_mlx/tests/non_metal`
so the Linux job still never imports `veloxquant_mlx/__init__.py` (and `mlx`).
`test_block_pool.py` now restores `sys.modules` to its prior state instead of
deleting entries, so it is safe to collect alongside the real package on macOS.
`test_landing_quality_claims.py` skips when `landing/` is absent (sdist). See
`docs/CI_AND_TESTING.md#the-non_metal-subdirectory`.

### Added

**Opt-in packed storage for KIVI** — `KVCacheConfig(method="kivi",
kivi_packed_storage=True)` selects `KIVIPackedKVCache`, which keeps aged-out
keys and values as bit-packed codes plus each group's min and max, instead of
writing rounded fp16 back. Output is bit-identical to `KIVIKVCache`. A new
Metal kernel (`veloxquant_mlx/metal/_kivi_packed_decode.py`) rebuilds the full
K/V on each fetch, with a pure-MLX fallback. Measured on Apple M4 (24 GB),
8,192-token prompt plus 64 decode tokens, medians of 3 runs:
`Qwen3-4B-4bit` at b=4 holds 394 MB of cache against 1246 MB, peak above
weights 1085 MB against 1776 MB, decode 5.1 against 8.3 tok/s; at b=2, 245 MB,
916 MB, and 7.7 against 12.8 tok/s. `Llama-3.2-1B-Instruct-4bit` at b=4: 88 MB
against 277 MB, 603 MB against 932 MB, 20.8 against 38.4 tok/s. It is a
memory-for-speed trade; the default is unchanged. Not batchable. Benchmark:
`benchmark_scripts/benchmark_kivi_packed.py`.

**`rvq_unpack_decode` Metal kernel for the packed `turboquant_rvq` key cache** —
`TurboQuantRVQKVCache` stores keys as two bit-packed uint32 index streams, but
`_dequantize_range` re-decoded the whole cached history on every fetch with
about ten separate MLX ops (unpack, codebook gather, add, inverse Hadamard,
fp32 norm rescale), running at 0.8 to 3.5% of the M4's calibrated memory
bandwidth. `veloxquant_mlx/metal/_rvq_unpack_decode.py` fuses all of it into
one dispatch that reads the over-allocated cache buffers in place. Kernel
alone: 3.1x (S=512) to 12.7x (S=32768) faster than the MLX path. End to end on
`mlx-community/Llama-3.2-1B-Instruct-4bit` (M4), decode tokens/sec improves
1.3x to 4.6x for 256 to 8192 token prompts (b=1 and b=2) with identical generated text and
unchanged peak memory; it remains slower than plain fp16 `KVCache`
(0.67x at 8192 tokens). Applies to fp16 keys with the Hadamard rotation and a
power-of-two `head_dim` up to 1024; otherwise the MLX path is used. The
existing `use_metal_kernels` switch (`None` auto, `False` forced MLX, `True`
require Metal) now also applies to `TurboQuantRVQKVCache`. Benchmarks:
`scripts/rvq_decode_baseline_bench.py --kernel`, `scripts/rvq_decode_e2e_bench.py`.

**`QFiltersKVCache` warns (or raises) before silently returning degraded output** —
a benchmark series against `mlx-community/Qwen3-8B-4bit` on a real
2,238-token prompt (`docs-site/blog/2026-09-17-qwen3-8b-qfilters-*`) found
that `QFiltersKVCache`'s default `qfilters_budget=512` produces a fully
reproducible generation collapse into repeated tokens — and that throughput
and the existing `compression_ratio` property both move smoothly as the
budget shrinks relative to context length, giving no signal that anything
is wrong. A follow-up budget sweep found the failure is a sharp coherence
cliff, not a gradual slope: word overlap against an fp16 reference sat flat
near zero from 23% to 80% token retention, then jumped roughly 20x between
80% and 92% retention. Two new `KVCacheConfig` fields close the visibility
gap: `qfilters_min_retention` (`float | None`, default `0.9`) and
`qfilters_on_low_retention` (`"warn" | "raise" | "ignore"`, default
`"warn"`). `QFiltersKVCache.update_and_fetch()`
(`veloxquant_mlx/cache/qfilters_cache.py`) now compares retained tokens
against true tokens seen on every call and, the first time retention drops
below the floor, either emits one `warnings.warn()` (default — fires once
per cache instance, not once per decode step) or raises `ValueError`
instead of continuing to return text nothing has verified is usable. The
threshold (0.9) and the shape of the risk are from one measured
prompt/model, not a universal guarantee, and the warning/error message
says so explicitly; `qfilters_min_retention=None` or
`qfilters_on_low_retention="ignore"` disables the check for callers who've
verified their own prompt shape is safe at a lower retention. No behavior
changes for any other cache method; no change to `QFiltersKVCache`'s
eviction logic itself, byte accounting, or Metal kernel dispatch — this is
purely a visibility guard around the existing, unmodified eviction path.

### Fixed

**`method="skvq"` channel reorder no longer wrecks real-model quality**
([#906](https://github.com/rajveer43/VeloxQuant-MLX/issues/906)) —
`SKVQKVCache` applied a range-sorted channel permutation, computed from the
first 128 rows, to every head unconditionally. In a first check on
`Qwen3-4B-4bit` (2,047 tokens of the repo docs) the permutation on **layer
0's keys alone** took 2-bit perplexity from 26.1 (no reorder) to 84.6, and on
all layers to 92.6 (fp16: 6.91); the permutation
itself transfers fine to later chunks (rank correlation 0.78, the same as an
oracle computed over the whole prefill), so it is the grouping, not drift,
that hurts. `_per_head_perms` now keeps the sorted order on a head only when
it strictly lowers that head's round-trip error on the chunk's non-sink rows
(the sinks are stored exact, so they no longer steer the order either) and
otherwise keeps the identity, so it can never be worse than identity on the
observed chunk. Measured on an M4 (MLX 0.32.4, WikiText-2 test, 2,047-token
prompt, paired NLL against fp16, one bit-identical run each, standard error
over 128-token blocks): on Qwen3-4B the chooser beats the old always-sort at
every key/value bit-width tried (2/2 +2.19 → +0.81, 4/4 +0.20 → +0.02; z from
-5 to -18 at 2,047 and 4,095 tokens) and is never worse than no reorder. On
Llama-3.2-1B the policies are statistically indistinguishable (4/4 +0.088
→ +0.082), so the fix removes a real failure on one model and is neutral on
the other. New regression tests pin the per-head guarantee, the identity
fallback and the tie rule.

**`veloxquant vlm-serve` no longer crashes when tracking loaded models** —
`_install_vlm_patch` (`veloxquant_mlx/cli/vlm_serve.py`) kept its list of
already-patched models in a `weakref.WeakSet`, but MLX's `nn.Module` defines
`__eq__` without `__hash__`, so weak references hash through their referent
and every server request raised `TypeError: unhashable type: 'Model'` while
checking membership — the application startup failed before the HTTP server
could accept a single request (`mlx-community/Qwen3.5-9B-MLX-4bit` on
`veloxquant vlm-serve --method turboquant_rvq`). The tracker is now
`_PatchedModelTracker`, an `id()`-keyed dictionary of weak references with a
finalizer callback that drops a model's entry when it is garbage-collected,
preserving both properties the weak set was chosen for: models are not
retained by the server's tracker, and a recycled `id()` from a freed model is
never confused with a still-live one. Two new regression tests in
`veloxquant_mlx/tests/cli/test_vlm_serve.py` cover unhashable models and
`id()` reuse after collection.

**`SlidingWindowKVCache` now actually evicts**
([#274](https://github.com/rajveer43/VeloxQuant-MLX/issues/274)) —
`SlidingWindowKVCache` (`veloxquant_mlx/cache/sliding_window_cache.py`)
claimed to bound a wrapped cache to the last `window_size` tokens, but its
`_rebuild_inner()` reset was gated behind `hasattr(fresh, "_k_indices")`,
an attribute name no currently-registered cache class actually has
(`TurboQuantKVCache` uses `_k_indices_packed`, `QJLKVCache` uses
`_k_signs`/`_k_norms`, `PolarQuantKVCache` uses `_k_angles`/`_k_radii`,
`SpectralQuantKVCache` uses yet another layout). The reset silently never
ran for any method: the deep-copied inner cache kept its already-grown
state and only had the current window's tokens re-appended on top, so
memory grew unbounded forever and `attend()` was computed over the full
accumulated history rather than the last `window_size` tokens (`len()`
meanwhile kept reporting the correct capped count, masking the bug).
Fixed by adding `reset()` to the `KVCache` ABC
(`veloxquant_mlx/core/abstractions.py`, non-abstract — defaults to raising,
since one existing decorator, `KVCacheProfiler`, already has an unrelated,
intentionally-different `reset()` that only clears its own stats) and
implementing it on all five standalone cache classes
(`TurboQuantKVCache`, `PolarQuantKVCache`, `QJLKVCache`,
`SpectralQuantKVCache`) plus the decorators that delegate to one
(`SlidingWindowKVCache`, `PooledKVCache`). Each `reset()` clears only token
storage, not quantizer/calibration state — `SpectralQuantKVCache`'s
externally-injected `calibrate()` rotation matrices survive a window
eviction unchanged, while `TurboQuantKVCache`'s online outlier-channel
detector (calibrated purely from the token stream itself) correctly
re-calibrates from scratch against the new window instead of keeping
channel picks from now-evicted tokens. `_rebuild_inner()` now calls
`self._inner.reset()` directly instead of `deepcopy` + attribute-guessing,
which is both correct and cheaper (no wasted copy of buffers about to be
cleared). `workload_replay_benchmark.py`'s `cache_eviction_reuse` workload
and its test no longer need the "only `n_tokens` is reliable" caveat —
`memory_bytes()` now plateaus across checkpoints once the window fills, as
verified directly against the issue's own repro (windowed `memory_bytes()`
and `attend()` output now exactly match a fresh cache fed only the true
last `window_size` tokens, vs. a `max_abs_error` of 2.18 before the fix).

**`xquant_residual_bits` default raised from `0` to `4`**
([#380](https://github.com/rajveer43/VeloxQuant-MLX/issues/380)) —
XQuant's cross-layer reuse (`XQuantKVCache`/`pair_layers`) assumed adjacent
transformer layers' K/V tensors are similar enough that a reuse layer can
borrow the anchor's quantization codes and just re-fit its own per-group
scale/zero. At the previously-shipped default `xquant_residual_bits=0`
(pure reuse, no correction), that assumption does not hold on real models:
measured cosine similarity between adjacent layers' real keys is ~0
(occasionally negative) on `Qwen2.5-0.5B-Instruct-4bit` and
`Llama-3.2-1B-Instruct-4bit`, not "highly similar" as the module docstring
assumed, and generation degraded to incoherent output at every
`xquant_base_bits` including near-lossless settings. The residual path
(`xquant_residual_bits`) already existed for exactly this case —
`test_uncorrelated_residual_recovers` documented that a sufficient residual
recovers quality even when layers are uncorrelated — but was left off by
default. `4` is the validated floor: it recovers coherent generation with
no correlation assumed, at a modest byte-budget cost (group-effective bits
~2.0 → ~4.5 at `group_size=2, base_bits=2`). A prior PR
([#384](https://github.com/rajveer43/VeloxQuant-MLX/pull/384)) had already
applied the docs-only half of the fix (a `field_schema` help-text warning);
this closes the remaining shipped-default half. `xquant.md` updated to
stop stating "highly similar" as fact and to document measured, not
assumed, effective bit-widths.

### Changed

**`method="skvq"` now defaults to 4-bit keys and 4-bit values**
([#906](https://github.com/rajveer43/VeloxQuant-MLX/issues/906)) —
`skvq_bits_key` and `skvq_bits_value` were 2/2 (the paper's setting, which
relies on offline KMeans calibration this adaptation does not have). Per-token
2-bit keys do not work on the models measured: even with the reorder fix
above, paired NLL against fp16 on WikiText-2 (2,047 tokens) is +0.81 on
`Qwen3-4B-4bit` (KIVI-2: +0.07) and +3.35 on `Llama-3.2-1B-Instruct-4bit`
(KIVI-2: +1.27). At 4/4 it is +0.020 and +0.082 (KIVI-4: +0.004 and +0.022),
still behind KIVI-4 on both. The accounted full-KV ratio at 2,078 cached
tokens drops from 4.95x to 3.08x (it varies with where the 128-token fp16
window ends, 2.76x to 3.14x across 543 to 4,126 tokens); that is key and value
byte *accounting*, not measured memory. Reproduce with
`benchmark_scripts/benchmark_skvq_realmodel.py`; results in
`figures/skvq/realmodel_wikitext_results.json`. Pass `skvq_bits_key=2, skvq_bits_value=2` to keep the old
behaviour.

**`enable_vectorized_attend` now defaults to `True`**
([#255](https://github.com/rajveer43/VeloxQuant-MLX/issues/255)) —
investigation into zero-copy KV-cache access
(`docs/ZERO_COPY_KV_CACHE_FINDINGS.md`) found that `TurboQuantKVCache`'s
`attend()` spent 89% of its wall time (11.3 of 12.7 ms/call, 500-token
cache, d=128, b=2) in a per-token Python bit-unpacking loop rather than in
attention math or in the NumPy↔MLX array-boundary crossing itself. The
existing `enable_vectorized_attend` flag (`KVCacheConfig`,
`turboquant_cache.py`) already replaces that loop with a vectorized
NumPy unpack for bit-widths 1/2/4 (3 keeps the scalar fallback) and was
verified bit-for-bit identical to the scalar path
(`test_vectorized_attend_matches_baseline`); it measures 26x faster
end-to-end (0.48 ms/call) but previously required opting in. Flipping the
default surfaces this win to every `turboquant_prod`/`turboquant_mse`
cache without code changes. The remaining ~7% (34 µs/call) of `attend()`
is genuine NumPy↔MLX marshaling structural to these caches' NumPy-backed
ring-buffer storage — see the findings doc for why a full MLX-native
rewrite isn't justified by the data, and where a true zero-copy path
(the `fused_sdpa`/VecInfer Metal kernel already demonstrates the end
state) would be worth prototyping instead.

### Added

**KV-cache-aware block pool allocator**
([#249](https://github.com/rajveer43/VeloxQuant-MLX/issues/249)) — new
`veloxquant_mlx/memory/` module addressing the fragmentation and repeated
malloc/free overhead of allocating KV-cache buffers per request.
`BlockPoolAllocator` (`block_pool.py`, no MLX dependency) pre-allocates a
fixed pool of fixed-size blocks up front and hands them out per request,
returning freed blocks to a LIFO free list for reuse instead of releasing
them back to the OS; keys and values can be tracked on independent free
lists (`PoolConfig.separate_kv`, default on) so asymmetric K/V pressure
doesn't cause cross-contention. `AllocationStats` tracks allocation count,
reuse count, exhaustion count, peak concurrent blocks, and fragmentation
(fraction of allocated-but-not-full blocks) — the metrics the issue asked
for, apart from wall-clock allocation latency which the benchmark measures
directly instead. `MLXBlockStorage` (`mlx_storage.py`) pairs with a pool to
provide the actual `mx.array` buffers, one per block id, reused in place
across requests, and supports different blocks holding different
compression formats (`fp16`/`fp32`/`int8`/`int4`/`int2`/`int1`) within one
pool. `PooledKVCache` (`pooled_cache.py`) wraps any existing `KVCache` so
its `append_key`/`append_value` calls check out and return blocks from a
shared pool without changing the wrapped cache's own compression logic —
mirrors the existing `SlidingWindowKVCache` wrapper pattern. New
`BlockPoolExhaustedError` (`core/exceptions.py`). 37 tests: 23 pure-Python
allocator tests in `tests/non_metal/test_block_pool.py` (no MLX required,
runs on the cheap `ubuntu-latest` non-metal CI lane) plus 14 MLX-dependent
tests in `veloxquant_mlx/tests/memory/`. Synthetic benchmark comparing
against naive per-token allocation
(`benchmark_scripts/benchmark_block_pool.py`, results committed at
`figures/block_pool/results.json`) shows allocations-per-request dropping
by roughly `block_size`x and >99% of steady-state allocations satisfied
from reused blocks; **tokens/sec is not yet a clean win** on this
microbenchmark — `mx.zeros()` is lazy/cheap in MLX so the naive baseline's
raw throughput isn't penalized the way a real allocator under memory
pressure or an eager backend would be, so the benchmark's own `note` field
says to read `allocations_per_request` and `n_reused`, not `tokens_per_sec`,
as the honest signal. No integration into the existing ~40
`veloxquant_mlx/cache/*.py` classes' internal storage yet — those still
manage their own capacity-sized buffers directly; `PooledKVCache` adds
pool-backed *accounting* around any of them without touching their
internals. Docs at `docs-site/docs/api/memory-api.md`.

**Block pool allocator now drives real `mlx_lm.generate()` traffic**
(follow-up to [#249](https://github.com/rajveer43/VeloxQuant-MLX/issues/249))
— the block pool allocator above shipped without a way to put it in a real
model's decode hot path: `PooledKVCache` only wraps VeloxQuant's own
standalone-method cache interface, which `mlx_lm.generate()` never drives.
New `PoolBackedKVCache` (`veloxquant_mlx/memory/pool_backed_cache.py`) is a
drop-in replacement for `mlx_lm.models.cache.KVCache` that implements
`update_and_fetch` directly — same contiguous-buffer growth strategy as the
stock class (attention needs one contiguous tensor per step; true
block-paged storage would need a per-step gather), but every growth step
now routes through `pool.allocate()`, and the growth chunk size is the
pool's configured `block_size` instead of a hardcoded `step=256`. New
`build_pooled_caches(model, pool, owner)` builds one per layer, all sharing
one pool/owner, as a drop-in for `make_prompt_cache()`. 15 new tests verify
bit-for-bit output parity against the stock `KVCache` (same random inputs,
same growth boundaries, same `trim`/`state` semantics) while also checking
pool accounting. Verified end-to-end against real Llama-3.2-3B-Instruct-4bit
generation
(`benchmark_scripts/benchmark_pool_backed_kvcache.py`, results committed at
`figures/block_pool/pool_backed_kvcache_results.json`): decode tokens/sec
and peak memory are within normal run-to-run noise between stock and pooled
caches on the identical prompt, and a second sequential request sharing the
same pool had **100% of its allocations satisfied by blocks the first
request had released** — real cross-request reuse on a real model, not a
synthetic replay. `PooledKVCache` is unchanged and still the entry point
for the 5 standalone methods; `PoolBackedKVCache` is the one to reach for
when the pool needs to actually drive live generation.

**Block pool allocator: exhaustion growth, concurrency safety, defrag,
owner protection, observability**
([#266](https://github.com/rajveer43/VeloxQuant-MLX/issues/266)) — five
robustness gaps identified in the allocator design (see the issue), all
closed in `veloxquant_mlx/memory/block_pool.py`, backward-compatible with
existing `PoolConfig`/`BlockPoolAllocator` call sites:

- **Growth on exhaustion.** New `PoolConfig.grow_on_exhaustion` (default
  `False`, so existing behavior is unchanged) — when set, an `allocate()`
  call that would otherwise raise `BlockPoolExhaustedError` instead grows
  the exhausted stream by just enough blocks to satisfy the request,
  capped by the new `PoolConfig.max_blocks` (`None` = unbounded). Growth
  past the cap still raises, and a failed allocation stays all-or-nothing
  even when partial growth happened along the way. New `AllocationStats.n_grown`
  counter.
- **Concurrency safety.** Every mutating and read method now acquires an
  internal `threading.Lock`, so one pool can be shared across threads or
  concurrent async request handlers without external synchronization.
  Verified with a 500-thread concurrent-allocate stress test (no lost or
  double-handed-out blocks) and an interleaved allocate/free stress test
  across 16 threads.
- **Shrink / defragmentation.** New `BlockPoolAllocator.shrink(stream,
  target_free)` permanently retires fully-free blocks down to a target
  free-block count, for giving memory back when a pool was sized for peak
  load that turned out much higher than steady state. In-use blocks are
  never touched. New `AllocationStats.n_retired` counter.
- **Owner collision protection.** New `BlockPoolAllocator.register_owner()`
  / `release_owner()` and `OwnerAlreadyActiveError`
  (`core/exceptions.py`). A second `register_owner()` call for an owner id
  that's still checked out now raises immediately, catching two different
  callers accidentally reusing the same id before one silently frees the
  other's blocks via `free_all()`. Ordinary repeated `allocate()` calls for
  a single request's own owner (e.g. `PoolBackedKVCache` growing over
  multiple steps) are unaffected — that continues to work exactly as
  before, since `allocate()` can't otherwise distinguish "same request
  growing" from "id collision" without the caller opting into the explicit
  check.
- **Observability.** New `BlockPoolAllocator.history`: a bounded
  (256-entry) deque of independent `AllocationStats` snapshots, one
  appended per mutating call, so recent fragmentation/exhaustion pressure
  trends are visible instead of only the current instant. New
  `AllocationStats.to_prometheus()` renders the live stats (or any history
  entry) as Prometheus text-exposition format for a `/metrics` endpoint.

24 new tests in `tests/non_metal/test_block_pool.py` (pure-Python, no MLX
dependency, 47 total in that file now) — the full existing `veloxquant_mlx/`
and `tests/non_metal/` suites pass with no regressions.

**RocketKV-adapted: two-stage KV cache compression**
([#239](https://github.com/rajveer43/VeloxQuant-MLX/issues/239)) — new
`method="rocketkv"`, inspired by "RocketKV: Accelerating Long-Context LLM
Inference via Two-Stage KV Cache Compression" (Behnam, Fu, Zhao, Tsai, Yu,
Tumanov; NVIDIA/Georgia Tech; ICML 2025, arXiv:2502.14051). Composes
coarse-grain permanent eviction (stage 1, directly reuses SnapKV-adapted)
with fine-grain dynamic per-decode-step top-k selection over the survivors
(stage 2, Hybrid Sparse Attention — a two-dimensional approximate-attention
reduction combining Quest-style paged sequence-dimension max/min summaries
with SparQ-style head-dimension top-k channel selection). An adaptive
formula (paper §3.6) splits a single `rocketkv_compression_ratio` knob
across both stages automatically. `MethodFamily.HYBRID`. No RocketKV-MT
(multi-turn) variant in this PR — see the issue for follow-up. New
`veloxquant_mlx/quantizers/rocketkv.py` (paged summaries, HSA scoring,
adaptive split) and `veloxquant_mlx/cache/rocketkv_cache.py`
(`RocketKVKVCache`), tests in
`veloxquant_mlx/tests/{quantizers,cache}/test_rocketkv*.py`, offline
benchmark in `benchmark_scripts/benchmark_rocketkv.py`, docs at
`docs-site/docs/algorithms/rocketkv.md`, adaptation rationale in
`paper/research/surveys/NEW_METHOD_SURVEY_V23.md`.

### Performance

**Wired the existing Q-Filters Metal eviction kernels into the cache**
([#179](https://github.com/rajveer43/VeloxQuant-MLX/issues/179)) — the
per-`(B, H)` Python loop on the calibrated path was already removed in
#173 (`qfilters_update_batched`), but the fused Metal kernels written and
tested alongside it (`qfilters_fused_evict`,
`veloxquant_mlx/metal/_qfilters_evict.py`) were never called from
`QFiltersKVCache` — the batched path always ran the pure-MLX
`mx.argsort` / `mx.take_along_axis` selection even when Metal was
available. `QFiltersKVCache` now resolves a three-state
`use_metal_kernels` flag (`None` auto-detect, `True` require, `False`
force pure-MLX — the same convention `VecInferKVCache` already uses) and
dispatches the over-budget branch of the calibrated/batched path to the
fused kernel when eligible. Verified bit-for-bit interchangeable with the
pure-MLX path it replaces via a new parametrized parity test (Metal
hardware only); the key-SVD fallback's per-head loop and the under-budget
passthrough are untouched. **Not yet benchmarked** — no before/after
TTFT or decode-throughput numbers exist for this path; that measurement
needs real Apple Silicon and remains open.

### Documentation

**Measured real-model perplexity for L2Norm after the RoPE offset fix**
([#190](https://github.com/rajveer43/VeloxQuant-MLX/issues/190),
validating [#174](https://github.com/rajveer43/VeloxQuant-MLX/issues/174))
— #174 generalized the #171 offset fix to `L2NormKVCache` and re-enabled
L2Norm as an arm in the Q-Filters generation-perplexity benchmark, but was
authored in a sandbox without MLX, so the fix shipped with unit-test
coverage and **no end-to-end numbers**. Ran
`benchmark_scripts/qfilters_real_model_perplexity.py` on
Llama-3.2-1B-Instruct-4bit (1024 tokens, budgets 128/256) on Apple
Silicon: against an fp16 baseline of ppl 4.050, L2Norm scores 20.469 at
budget 128 and 9.529 at budget 256, landing between calibrated Q-Filters
(16.307 / 8.476) and the key-SVD fallback (23.645 / 13.358) at both
points. The budget-responsive curve confirms the offset fix end-to-end —
pre-#174 position drift grows without bound with sequence length and would
flatten every arm regardless of budget. Documented in
`docs-site/docs/algorithms/knorm.md`, replacing its "no model-level
benchmark has been run" note. **Scope**: one model, two budgets — larger
models and a wider sweep remain open under
[#181](https://github.com/rajveer43/VeloxQuant-MLX/issues/181) /
[#180](https://github.com/rajveer43/VeloxQuant-MLX/issues/180); L2Norm
TTFT/throughput is still unmeasured. Docs only, no code changes.

**Reviewed StreamingLLM-adapted's RoPE position semantics against the paper**
([#189](https://github.com/rajveer43/VeloxQuant-MLX/issues/189)) — the
implementation already preserved original absolute token positions after
eviction rather than the paper's cache-slot renumbering (a deliberate
divergence noted briefly in the docs since the #171 offset fix), but this
had never been reviewed against the paper explicitly, and unlike every
other eviction cache in the library, `StreamingLLMKVCache` had **no
regression test** guarding the `_true_offset`/`#171` fix. Added three
offset-tracking tests to `test_streaming_llm_cache.py` (mirroring the
KNorm/SnapKV/TOVA/Q-Filters coverage: true position through sustained
eviction, block-size advance on prefill, and correctness across a
prefill-then-decode mix), and expanded `docs-site/docs/algorithms/streaming_llm.md`
with a full review section explaining why absolute-position preservation
was kept over the paper's renumbering (RoPE relativity makes it exact;
consistency with every sibling cache; avoids a per-step re-rotation cost;
the cache-wrapper boundary can't implement the paper's scheme cleanly
anyway). **Not measured**: whether the paper's renumbering scheme would
produce different generation quality — that needs real model inference
and remains open, same as [#187](https://github.com/rajveer43/VeloxQuant-MLX/issues/187).

**Reviewed SnapKV-adapted's RoPE position semantics against the paper**
([#188](https://github.com/rajveer43/VeloxQuant-MLX/issues/188)) — unlike
StreamingLLM, the SnapKV paper doesn't define a position-renumbering scheme
at all (it compresses the cache once, at the end of prefill, before
generation starts); common HF-`DynamicCache`-based reference
implementations instead fall back to the retained-row-count convention this
repo's `#171` fix moved away from. Reviewed why absolute-position
preservation isn't a stylistic choice here but the behavior mathematically
required by how the eviction mechanism works: SnapKV selects from K rows
the model already rotated with RoPE during its own prefill forward pass, so
survivors' rotations are permanently baked in before eviction happens —
reporting anything but their true position would break RoPE's
relative-distance identity. Unlike StreamingLLM (continuous per-step
eviction), a hypothetical renumbering scheme here would only cost a
one-time `O(budget)` re-rotation right after prefill compression — still not
worth implementing, since exact positions already require none. Test
coverage already existed
(`test_offset_tracks_true_position_not_retained_rows` plus the
chunked-prefill offset assertions) — no code or test changes needed, this
was purely a documentation review. Added to
`docs-site/docs/algorithms/snapkv.md`.

### Fixed

**RoPE positions after eviction in TOVA-adapted**
([#175](https://github.com/rajveer43/VeloxQuant-MLX/issues/175)) — audited
H2O-adapted and TOVA-adapted for the same class of defect fixed for
Q-Filters, L2Norm, SnapKV, and StreamingLLM. Findings:

- **H2O-adapted already fixed** (shipped in v0.44.4, predating this audit):
  `self.offset` already tracks the true absolute step count directly, and
  because H2O renumbers positions to close gaps when an interior eviction
  happens (e.g. with `h2o_n_sink > 0`), it additionally re-rotates the
  shifted survivors — a stronger fix than the other caches need, since they
  never renumber. No change required.
- **TOVA-adapted carried the defect**: `self.offset` reported the retained
  row count rather than the true absolute token position once eviction
  pinned the kept set at `tova_budget`. `tova_update` drops exactly the
  evicted row and keeps the rest in temporal order (never renumbers), so
  the same `_true_offset` counter that sufficed for Q-Filters/L2Norm applies
  directly — no `offset` property split like SnapKV's was needed, since
  `TOVAKVCache.update_and_fetch` fully resets `self.keys`/`self.values`/
  `self.offset` on every call, prefill and decode alike.

Regression tests added to `test_tova_cache.py` mirroring the Q-Filters/L2Norm
coverage: offset tracks true position through sustained eviction, advances
by block size on prefill, and stays correct across a prefill-then-decode mix.

**RoPE positions after eviction in L2Norm-adapted**
([#174](https://github.com/rajveer43/VeloxQuant-MLX/issues/174)) — carried
the same defect fixed earlier for Q-Filters, SnapKV, and StreamingLLM:
`self.offset` reported the **retained row count** rather than the true
absolute token position once eviction pinned the kept set at
`knorm_budget`. `mlx_lm` rotates both the query and the incoming key at
`offset=cache.offset` *before* `update_and_fetch` runs, so subsequent
tokens were rotated at a stale, non-advancing position — the offset drift
that excluded L2Norm as a fair baseline in Q-Filters benchmarks.

L2Norm's `knorm_update` already restores kept rows to temporal order after
top-k selection (never renumbers survivors), so the same fix that sufficed
for Q-Filters applies directly: a `_true_offset` counter incremented by the
incoming block size `S`, reported as `self.offset` after every
`update_and_fetch` call. Unlike SnapKV, no `offset` property split was
needed — `L2NormKVCache.update_and_fetch` fully resets
`self.keys`/`self.values`/`self.offset` on *every* call (prefill and decode
alike), so the base class's cursor arithmetic never observes the true
position as a stale row count between calls.

Regression tests added mirroring the Q-Filters/SnapKV coverage: offset
tracks true position through sustained eviction, advances by block size
(not retained rows) on prefill, and stays correct across a prefill-then-decode
mix. L2Norm can now be re-enabled as a fair comparison arm in Q-Filters
benchmarks.

**RoPE positions after eviction in SnapKV-adapted and StreamingLLM-adapted**
([#171](https://github.com/rajveer43/VeloxQuant-MLX/issues/171)) — both
carried the same defect fixed earlier for Q-Filters: `self.offset` reported
the **retained row count** rather than the true absolute token position.
`mlx_lm` rotates both the query and the incoming key at
`offset=cache.offset` *before* `update_and_fetch` runs, so once eviction
started every subsequent token was rotated at the wrong position. Measured
over 200 decode steps after a 64-token prefill at budget 32:

- **StreamingLLM** — offset froze at **32** while the true position reached
  **263** (drift **+231**, growing without bound once the window saturated).
- **SnapKV** — offset advanced but stayed **exactly 32 behind**, the constant
  deficit being the tokens dropped during prefill compression.

Both preserve original positions (`snap_select_indices` returns kept indices
sorted ascending; StreamingLLM's window drops rows without renumbering) and
RoPE is relative, so reporting the true position is sufficient — survivors
need no re-rotation, unlike H2O/Keyformer which renumber.

SnapKV needed more than the `_true_offset` counter that sufficed for
StreamingLLM: its decode path appends deltas, so the base class's cursor
arithmetic and return slice (`self.keys[..., :self.offset, :]`) genuinely
require the row count. `offset` is now a property yielding the row count
while the base class is on the stack and the true position outside it.

Note this diverges from the StreamingLLM paper, which assigns positions by
index *within* the cache; matching that would require re-rotating every
survivor each step. Recorded in the cache docstring.

Two existing tests asserted `offset == retained rows` — the old meaning —
and were updated, with a dedicated regression test added.

**A2ATS-adapted paper-fidelity fixes** ([#29](https://github.com/rajveer43/VeloxQuant-MLX/issues/29)) —
four deviations from the source paper (He et al., ACL 2025 Findings), three
of which contradicted its equations rather than knowingly adapting them:

- **Far keys are no longer rotated.** `a2ats_apply_windowed_rope` applied a
  fixed `R_window` rotation to out-of-window keys. Paper Eq. (12) leaves them
  **unrotated** (`k̃_i = k_i`), with the constant `R_b` belonging on the
  *query* (Eq. 11, `u_ij = q_i R_b k_j^T`). The old form computed
  `q_i R_w^T k_j^T` — wrong operand, wrong direction — and left far keys in a
  rotated frame, defeating the position-decoupling that makes a shared
  codebook viable (§3.1, Observation 2). Adds `a2ats_apply_far_query_rope`
  for the query-side half, exposed as `A2ATSKVCache.far_query_rope`.
- **`b` is now independent of `w`.** The far-token offset was derived from
  `a2ats_window`, hardcoding `b == w`; the paper's §5.1 uses `w=64`,
  `b=2048`. New `a2ats_b` config field (default `2048`).
- **Distance gating tracks the decode position.** Rotated keys were written
  into the parent `KVCache`, which never revisits them — freezing each
  token's near/far class at write time, so a token classified "near" during
  prefill kept exact RoPE forever. The cache now stores *pre-RoPE*
  reconstructions and re-applies windowed RoPE to the accumulated cache each
  step, against the current query position. Costs an `O(total_tokens)` pass
  per step, inherent to honest gating under this protocol.
- **The paper's Eq. (14) assignment is now implemented.** Adds
  `a2ats_query_second_moment`, `a2ats_cholesky_factor`, and
  `a2ats_h_weighted_assignment` — the `H`-weighted quadratic form, computed
  exactly via the Eq. (15)–(18) Cholesky identity. Enabled by the new
  `a2ats_query_h` config field. The previous cosine blend is retained as a
  documented *substitute* for the decode path (no calibrated `H` available),
  not relabeled as the paper's estimator.

Benchmark now measures **attention-score** error rather than key-vector
error — under Eq. (12) far keys are intentionally unrotated, so the old
target scored the method's design as error. Windowed RoPE still loses to
always-exact in both geometries (2.9x / 8.3x), and this **survived** the
fixes: the near bucket is now numerically identical to always-exact (max gap
`5e-07`), so the entire penalty is far tokens (~92–96% of the sequence).
Sweeping `b` does not remove it. Tests: 51 → 67, including the strengthened
Eq. (12) assertion that the old `R_window` bug slipped past.

**AdaKV-proxy: the default configuration was not adaptive** ([#31](https://github.com/rajveer43/VeloxQuant-MLX/issues/31)) —
`adakv_target_avg_bits` defaulted to `2.0` while `adakv_lo_bit` defaulted to
`2`. Because per-head adaptation requires headroom on both sides of the target
(raising one head must be payable by lowering another), a target sitting exactly
on the floor forced *every* head to `lo_bit` for every possible importance
vector. The shipped default was therefore bit-identical to plain KIVI while the
docs advertised per-head adaptation. The default is now `2.5`, and
`allocate_head_bits` emits a `UserWarning` when the target sits at or outside an
endpoint of the allowed set rather than silently flattening.

**AdaKV-proxy: clamp-before-normalize saturated the allocation** — the
real-valued per-head budget was computed as
`clip(importance_share × H × target, lo, hi)`. Since raw key-norm variances span
orders of magnitude, this pinned nearly every head to `lo` or `hi` and discarded
the interior ordering that the snap and greedy-correction passes exist to act
on: importance vectors differing by 10 000× produced byte-identical allocations.
Replaced with rank-normalisation to a bounded, mean-centred spread placed around
the target, so the mean lands on the budget by construction and no single
extreme head can flatten the result.

**AdaKV-proxy: allocation depended on head ordering** — greedy correction scanned
heads in index order and kept the first strict minimum, so `[10,1,1,1]` and
`[1,1,1,10]` starved different heads. Ties are now broken on importance, making
the allocation permutation-equivariant for distinct importances. (With exact ties
and an indivisible budget some tied head must still lose a bit — an
integer-allocation fact, now documented rather than incidental.)

**AdaKV-proxy: corrected an inverted claim about the importance signal** — the
docstring and docs described inter-token key-norm variance as "a proxy for high
attention entropy". It is the opposite: high norm-variance indicates a few
outlier-magnitude tokens dominating the logits, i.e. an attention-*sparse* head,
which Ada-KV (§3.3, Fig. 1b) would give *less* budget. The signal is sound for
allocating bits — it measures quantization sensitivity — but it is a *different*
criterion from the paper's, not an approximation of it. Now stated plainly and
pinned by a test.

### Added

**`compute_head_attention_entropy`** — an AdaKV-proxy importance signal that
carries Ada-KV's own sign: dispersed heads score higher and receive more budget.
Estimates per-head attention entropy over an observation window using the
keys-as-proxy-queries substitution already established by SnapKV-adapted,
normalised by `ln(S)`. Select via `adakv_importance="attention_entropy"`;
window size via `adakv_obs_window` (default 32).

**`KVCacheConfig`** — new fields `adakv_importance`
(default `"norm_variance"`) and `adakv_obs_window` (default `32`).

### Changed

- `adakv_target_avg_bits` default `2.0` → `2.5` (see above).
- `benchmark_scripts/benchmark_adakv.py` now sweeps targets inside the adaptive
  range and adds an `attention_entropy` arm at matched budget.

<!-- version list -->

## v0.97.0 (2026-12-06)

### Bug Fixes

- **blog**: Use $ math delimiters in KIVI post so the docs build passes
  ([#1043](https://github.com/rajveer43/VeloxQuant-MLX/pull/1043),
  [`b951f6c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b951f6c7119b42bb9bd8240d4d1da2e49c58abf5))

- **cache**: Roll back byte counters on trim() for cachegen, minicache, xquant (#1032)
  ([#1034](https://github.com/rajveer43/VeloxQuant-MLX/pull/1034),
  [`77ee1a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/77ee1a6a1674b0192cfd7f72350d6c42c039008f))

### Chores

- **landing**: Switch Plausible analytics to new site ID
  ([#1037](https://github.com/rajveer43/VeloxQuant-MLX/pull/1037),
  [`1e6d021`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1e6d0214a162cd4a6995390db46dd54b99fbb727))

### Documentation

- **blog**: Add end-to-end KIVI walkthrough with LaTeX rendering
  ([#1043](https://github.com/rajveer43/VeloxQuant-MLX/pull/1043),
  [`b951f6c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b951f6c7119b42bb9bd8240d4d1da2e49c58abf5))

- **blog**: Clarify what the KIVI implementation reproduces
  ([#1043](https://github.com/rajveer43/VeloxQuant-MLX/pull/1043),
  [`b951f6c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b951f6c7119b42bb9bd8240d4d1da2e49c58abf5))

- **mlx-lm-integration**: State that save_prompt_cache output from VeloxQuant caches cannot be
  loaded (#1033) ([#1035](https://github.com/rajveer43/VeloxQuant-MLX/pull/1035),
  [`4c0ad8c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4c0ad8c03cb5c77ece6c97832e17be7e93d94bbf))

### Features

- **cache**: Add opt-in packed storage for KIVI
  ([#1050](https://github.com/rajveer43/VeloxQuant-MLX/pull/1050),
  [`b694859`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b6948591361dbb15e390b7423c6f15a7ca49284d))

- **cache**: Save/load prompt caches that actually round-trip (#1033)
  ([#1036](https://github.com/rajveer43/VeloxQuant-MLX/pull/1036),
  [`8e2c023`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8e2c023c3eeac338c4b136ee217a24c7cb2eb020))


## v0.96.1 (2026-11-29)

### Bug Fixes

- **kitty**: Charge fp16 for single-token key decode, which is stored exactly
  ([#1017](https://github.com/rajveer43/VeloxQuant-MLX/pull/1017),
  [`2ffbe9b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2ffbe9b8af4eb20aef8bc777ba0d80abfd39bd1f))

### Chores

- **seo**: Add search keywords to PyPI metadata, JSON-LD and the README tagline
  ([#1026](https://github.com/rajveer43/VeloxQuant-MLX/pull/1026),
  [`fe708eb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fe708eb173f5bbba1156404afa3a62d63ee9c817))

- **seo**: Redirect the netlify.app host, link PyPI to the site, fill in sitemap and JSON-LD
  ([#1023](https://github.com/rajveer43/VeloxQuant-MLX/pull/1023),
  [`b3d9eef`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b3d9eef9f367e0f59a5079738047c4ea20ed8379))

### Documentation

- Add CITATION.cff ([#1014](https://github.com/rajveer43/VeloxQuant-MLX/pull/1014),
  [`91b197a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/91b197ad3c2758577e69eebccd25d788aeb70214))

- Fix README CI claim and split the PR template for docs-only PRs
  ([#1015](https://github.com/rajveer43/VeloxQuant-MLX/pull/1015),
  [`e311f26`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e311f261099b69333f5b38e84ff99ab312b88bfe))

- Keep one canonical description of the release process
  ([#1012](https://github.com/rajveer43/VeloxQuant-MLX/pull/1012),
  [`1ecae09`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1ecae09e4fad75b05529c23c1db31987f7ff4b93))

- Link the INITE Atlas listing from the README and landing page
  ([#1029](https://github.com/rajveer43/VeloxQuant-MLX/pull/1029),
  [`0e93eae`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0e93eae3312743adbdbd92ff75a2fa7b4ee75a94))

- Link the Startuply profile and good first issues from the README and landing page
  ([#1027](https://github.com/rajveer43/VeloxQuant-MLX/pull/1027),
  [`36ae920`](https://github.com/rajveer43/VeloxQuant-MLX/commit/36ae92013d89b902a42a5740fa05ac4c7113de23))

- Use veloxquant.dev as the only docs domain
  ([#1011](https://github.com/rajveer43/VeloxQuant-MLX/pull/1011),
  [`0b4d050`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0b4d050de3ac574ecf414c37621164ca3c2627fb))

- **citations**: Fix method count, SnapKV authors/venue, and entry years
  ([#1010](https://github.com/rajveer43/VeloxQuant-MLX/pull/1010),
  [`a086889`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a0868893dbf83baa76bcd071d1d6b95865f8c3a0))

- **citations**: Replace SpectralQuant placeholder arXiv link
  ([#1009](https://github.com/rajveer43/VeloxQuant-MLX/pull/1009),
  [`04698a4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/04698a4fc34c8154c1d0b8e34909a5675200d7f2))

- **contributing**: Add an AI-assisted contribution policy
  ([#1013](https://github.com/rajveer43/VeloxQuant-MLX/pull/1013),
  [`9e97d70`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9e97d7064e4c6e22ce7900342de3cefaf837ac92))

- **notice**: Make NOTICE informational under plain MIT
  ([#1008](https://github.com/rajveer43/VeloxQuant-MLX/pull/1008),
  [`3443eeb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3443eebdad615b566509891d6b21164667613193))

- **readme**: Restructure the README around what it is, at a glance, performance and findings
  ([#1028](https://github.com/rajveer43/VeloxQuant-MLX/pull/1028),
  [`f4031f3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f4031f324f31dc28620eaf7a6235d1639c9c6147))

- **security**: Define supported releases and hotfix delivery
  ([#1024](https://github.com/rajveer43/VeloxQuant-MLX/pull/1024),
  [`70a64be`](https://github.com/rajveer43/VeloxQuant-MLX/commit/70a64be40c091793306643accaa2610419bf131a))

- **security**: Define UI server and artifact scope
  ([#1025](https://github.com/rajveer43/VeloxQuant-MLX/pull/1025),
  [`014a59d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/014a59dc6de81f50bc06b3315a5d98c57e2fc1e0))


## v0.96.0 (2026-11-22)

### Bug Fixes

- **gear**: Validate arguments and scatter outliers without flattening heads
  ([#975](https://github.com/rajveer43/VeloxQuant-MLX/pull/975),
  [`363143a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/363143a903e5b65ecfb1e651fccad5dc1f642542))

- **palu**: Validate arguments, reject non-finite prefill KV, share the hi/lo split
  ([#976](https://github.com/rajveer43/VeloxQuant-MLX/pull/976),
  [`29ef465`](https://github.com/rajveer43/VeloxQuant-MLX/commit/29ef465aebbb19f9b2e3ab783df9eb2833a5cfdb))

- **svdq**: Validate arguments, reject non-finite prefill KV before it reaches the running Gram
  ([#977](https://github.com/rajveer43/VeloxQuant-MLX/pull/977),
  [`385621a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/385621a823e5316b9379b5188190ed1cabbeb595))

- **zipcache**: Validate arguments, report NaN/Inf prefill chunks, keep byte counters honest on trim
  ([#979](https://github.com/rajveer43/VeloxQuant-MLX/pull/979),
  [`a46fd83`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a46fd831534b2165d1773e1f613fa4961b10e2bb))

### Documentation

- **landing**: Remove the Ollama / LM Studio audience note
  ([`83310b8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/83310b87706616139cdb1b2e09e4fcfcf7bb45af))

- **readme**: Link the Learn AI wiki article
  ([#1005](https://github.com/rajveer43/VeloxQuant-MLX/pull/1005),
  [`856e32b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/856e32bb9ecae1b02967d25078c87e337abb9c61))

### Features

- **landing**: Link the Learn AI wiki article from the footer (#978)
  ([#980](https://github.com/rajveer43/VeloxQuant-MLX/pull/980),
  [`53677e6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/53677e6fdcc2834edd5cb7e23d943dd0ab5eb4d9))

### Performance Improvements

- **svdq**: Cache latent_group_slices so decode-path validation costs nothing
  ([#977](https://github.com/rajveer43/VeloxQuant-MLX/pull/977),
  [`385621a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/385621a823e5316b9379b5188190ed1cabbeb595))


## v0.95.4 (2026-11-16)

### Bug Fixes

- **landing**: Label calculator figures as estimates and stop applying key-only ratios to the whole
  cache (#935) ([#965](https://github.com/rajveer43/VeloxQuant-MLX/pull/965),
  [`3afae60`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3afae60cc5c98c88ef6889549c475917d4ec41d1))

- **landing**: Remove 98% peak-memory claim from stat card and mockups (#930)
  ([#963](https://github.com/rajveer43/VeloxQuant-MLX/pull/963),
  [`200dd53`](https://github.com/rajveer43/VeloxQuant-MLX/commit/200dd539cb45b10381c30ec7abf012021c802bef))

- **landing**: State requirements next to the install CTA (#933)
  ([#964](https://github.com/rajveer43/VeloxQuant-MLX/pull/964),
  [`3d1e014`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3d1e014084965eff45c9bb47b316fbb75f12e3ad))

- **vecinfer**: Carry the live length through memory-bound state (#967)
  ([#974](https://github.com/rajveer43/VeloxQuant-MLX/pull/974),
  [`04af376`](https://github.com/rajveer43/VeloxQuant-MLX/commit/04af376d2df565a3dd5945d2fe1ea3c7f0065beb))

- **vecinfer**: Reconcile per-head smooth with H_kv so GQA keys and queries cancel (#969)
  ([#972](https://github.com/rajveer43/VeloxQuant-MLX/pull/972),
  [`24e6750`](https://github.com/rajveer43/VeloxQuant-MLX/commit/24e67501f3e8a1736ca18ee57e278d4daaf7d636))

- **vecinfer**: Reject unusable smooth factors at construction (#970)
  ([#973](https://github.com/rajveer43/VeloxQuant-MLX/pull/973),
  [`00c6a67`](https://github.com/rajveer43/VeloxQuant-MLX/commit/00c6a6772177c32d058c8b9ab8a8e894f18cab67))

- **vecinfer**: Save and restore fp16 K/V in stash-mode state (#968)
  ([#971](https://github.com/rajveer43/VeloxQuant-MLX/pull/971),
  [`c7dd635`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c7dd635afdf5321fb47e7eed125b52768f482a91))

### Chores

- **landing**: Break hero subhead before test figures, fix PyPI icon viewBox
  ([#959](https://github.com/rajveer43/VeloxQuant-MLX/pull/959),
  [`7934d36`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7934d3627b813538ee3664b54a94629333d64c8a))

- **landing**: Drop test figures from hero subhead
  ([#959](https://github.com/rajveer43/VeloxQuant-MLX/pull/959),
  [`7934d36`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7934d3627b813538ee3664b54a94629333d64c8a))

- **landing**: Rewrite hero copy in plain language
  ([#959](https://github.com/rajveer43/VeloxQuant-MLX/pull/959),
  [`7934d36`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7934d3627b813538ee3664b54a94629333d64c8a))

### Continuous Integration

- **release**: Switch from per-merge releases to a weekly Sunday release (#960)
  ([#961](https://github.com/rajveer43/VeloxQuant-MLX/pull/961),
  [`587f406`](https://github.com/rajveer43/VeloxQuant-MLX/commit/587f4063b375e4a5732021049be77ee52e4affd7))

### Documentation

- Clarify landing page quality claims ([#962](https://github.com/rajveer43/VeloxQuant-MLX/pull/962),
  [`fefcf2a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fefcf2af9ededd5e6e7e2c928a25b6d642566fb9))

- **landing**: Add a plain-English takeaway under every benchmark chart and table (#947)
  ([#966](https://github.com/rajveer43/VeloxQuant-MLX/pull/966),
  [`53ba66f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/53ba66f4c468f70ebe490c8d16ecada1602240a3))


## v0.95.3 (2026-11-12)

### Bug Fixes

- **landing**: Fix mobile overflow, touch targets and contrast found by render audit (#950)
  ([#952](https://github.com/rajveer43/VeloxQuant-MLX/pull/952),
  [`26028c3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/26028c377a33b256c96d2f9fe6b38601adc3d84b))

- **landing**: Make the install snippet complete and runnable (#934)
  ([#955](https://github.com/rajveer43/VeloxQuant-MLX/pull/955),
  [`2b4f5e2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2b4f5e26ef7e67d2896057d3b2365a3b8a4bab8f))

- **landing**: Trim nav and footer links, fix dead Discord invite (#945)
  ([#956](https://github.com/rajveer43/VeloxQuant-MLX/pull/956),
  [`1e30fc0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1e30fc018f9f4e37b0548f27f048c8d95fa7c8a9))

### Chores

- **deps**: Bump github/codeql-action/analyze from 4.39.1 to 4.39.3
  ([#954](https://github.com/rajveer43/VeloxQuant-MLX/pull/954),
  [`bd6f29a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bd6f29a6e4c0b78f3a2865e9f0371bda69f4de3d))

- **deps**: Bump github/codeql-action/init from 4.39.1 to 4.39.3
  ([#953](https://github.com/rajveer43/VeloxQuant-MLX/pull/953),
  [`5ccc1f0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5ccc1f0d8eca7ec20e06832733952c2ab2e5eb82))


## v0.95.2 (2026-11-06)

### Bug Fixes

- **landing**: Make version numbers consistent and sync them on release (#941)
  ([#951](https://github.com/rajveer43/VeloxQuant-MLX/pull/951),
  [`5e97c73`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5e97c73033582b3323e399de96258666d99c1ba3))


## v0.95.1 (2026-11-04)

### Bug Fixes

- **kvquant**: Fit key levels per (batch, head) instead of from batch element 0 (#889)
  ([#927](https://github.com/rajveer43/VeloxQuant-MLX/pull/927),
  [`616e946`](https://github.com/rajveer43/VeloxQuant-MLX/commit/616e946c21533d531f32d2ab0dfa249df3169cd7))


## v0.95.0 (2026-11-03)

### Bug Fixes

- **vlm-serve**: Track patched models by weak id since MLX nn.Module is unhashable
  ([#920](https://github.com/rajveer43/VeloxQuant-MLX/pull/920),
  [`86313a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/86313a6602f3f158706b68b4c19c61c4738769d5))

### Chores

- **deps**: Bump follow-redirects from 1.16.0 to 1.16.2 in /docs-site
  ([#924](https://github.com/rajveer43/VeloxQuant-MLX/pull/924),
  [`42d26e8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/42d26e8bc112530dfb70471c14ea75a05de8a30b))

- **landing**: Switch Plausible analytics to new site ID
  ([`c8b3bbe`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c8b3bbe3b581889d49b3edf5b69504f1509c59fc))

### Documentation

- **changelog**: Separate the vlm-serve entry from the previous paragraph
  ([#920](https://github.com/rajveer43/VeloxQuant-MLX/pull/920),
  [`86313a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/86313a6602f3f158706b68b4c19c61c4738769d5))

### Features

- **landing**: Add a "Use cases" section (#923)
  ([#926](https://github.com/rajveer43/VeloxQuant-MLX/pull/926),
  [`7e72591`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7e725912cfdebd5438685cb740180d732083b672))


## v0.94.22 (2026-11-02)

### Bug Fixes

- **skvq**: Keep channel reorder only where it helps and default to 4-bit keys/values (#906)
  ([#921](https://github.com/rajveer43/VeloxQuant-MLX/pull/921),
  [`e604463`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e6044630fac43cb4678b694c4e22f4860e5ebaf0))

### Chores

- **deps**: Bump joi from 17.13.8 to 17.13.9 in /docs-site
  ([#925](https://github.com/rajveer43/VeloxQuant-MLX/pull/925),
  [`b00d109`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b00d1097532c6e447ef470a939bc65ba310a3df0))

- **deps**: Bump qs from 6.15.2 to 6.15.4 in /docs-site
  ([#914](https://github.com/rajveer43/VeloxQuant-MLX/pull/914),
  [`337b66c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/337b66ccf653092e6790f24f1b4a0e9b64ccfab5))

### Continuous Integration

- Move macOS runners from macos-14 to macos-15
  ([#922](https://github.com/rajveer43/VeloxQuant-MLX/pull/922),
  [`9da2a64`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9da2a64efcd9d0fa472300133d661a81a3eaa1ec))


## v0.94.21 (2026-10-30)

### Bug Fixes

- **palu**: Add palu_min_fit_rows so the projection is fit on enough rows, not the first chunk
  (#891) ([#918](https://github.com/rajveer43/VeloxQuant-MLX/pull/918),
  [`ebe4a2e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ebe4a2eaddeb6a8218d729023e045078322071d7))


## v0.94.20 (2026-10-30)

### Bug Fixes

- **xkv**: Refit the shared basis on every prefill chunk, not only the first (#892)
  ([#917](https://github.com/rajveer43/VeloxQuant-MLX/pull/917),
  [`586a235`](https://github.com/rajveer43/VeloxQuant-MLX/commit/586a2357d68d12d969a153867225491ee2270f74))


## v0.94.19 (2026-10-30)

### Bug Fixes

- **kvtc**: Refit the key/value basis on every prefill chunk, not only the first (#893)
  ([#916](https://github.com/rajveer43/VeloxQuant-MLX/pull/916),
  [`f23c526`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f23c526e5d875a13ec009a2258a9163365fa6468))


## v0.94.18 (2026-10-30)

### Bug Fixes

- **svdq**: Refit the key basis on every prefill chunk, not only the first (#890)
  ([#915](https://github.com/rajveer43/VeloxQuant-MLX/pull/915),
  [`cab721c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cab721c1f5efb0e1508ab7db3322b0607a877124))

### Documentation

- **readme**: Lead with the problem and the measured findings
  ([`b8c9b80`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b8c9b8070fa8b2fd8a1e004edc74aaefd08d89d4))


## v0.94.17 (2026-10-28)

### Bug Fixes

- **config**: Warn when bit_width_inlier is named for a method that ignores it (#901)
  ([#912](https://github.com/rajveer43/VeloxQuant-MLX/pull/912),
  [`828d23f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/828d23f67d3e66975b57a7de7f93ffba21175b2f))

### Chores

- **deps**: Bump postcss-selector-parser in /docs-site
  ([#909](https://github.com/rajveer43/VeloxQuant-MLX/pull/909),
  [`42328d3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/42328d3c2ede56c4a7aff6244c05b78ee6ce332c))


## v0.94.16 (2026-10-27)

### Bug Fixes

- **svdq,palu**: Trim() to empty resets the fitted basis and accounting (#898, #899)
  ([#908](https://github.com/rajveer43/VeloxQuant-MLX/pull/908),
  [`21b0902`](https://github.com/rajveer43/VeloxQuant-MLX/commit/21b0902e11139c22652cb80ae0fe7b55a869eb37))

- **xkv**: Trim() to empty resets the shared SVD basis and accounting (#897)
  ([#907](https://github.com/rajveer43/VeloxQuant-MLX/pull/907),
  [`8f4b45d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8f4b45d0d830e96edaab28692cc352694848ba41))

### Chores

- **deps**: Bump actions/setup-python from 7.0.0 to 7.1.0
  ([#896](https://github.com/rajveer43/VeloxQuant-MLX/pull/896),
  [`681fe79`](https://github.com/rajveer43/VeloxQuant-MLX/commit/681fe79fac058c5d67f37de2548a4f4be692a845))

- **deps**: Bump body-parser from 1.20.6 to 1.20.9 in /docs-site
  ([#885](https://github.com/rajveer43/VeloxQuant-MLX/pull/885),
  [`b0ab7b6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b0ab7b6454a76412e2c4851b4977b96c3c552ec9))

- **deps**: Bump fast-uri from 3.1.8 to 3.1.9 in /docs-site
  ([#884](https://github.com/rajveer43/VeloxQuant-MLX/pull/884),
  [`184e0f9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/184e0f9a8efb68eb92f939b3984a3db25a7734d9))

- **deps**: Bump filelock from 3.29.0 to 4.2.1 in /scripts
  ([#883](https://github.com/rajveer43/VeloxQuant-MLX/pull/883),
  [`43d069d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/43d069d54d6f176db90c5b21a72df6c361173b9c))

- **deps**: Bump github/codeql-action/analyze from 4.39.0 to 4.39.1
  ([#894](https://github.com/rajveer43/VeloxQuant-MLX/pull/894),
  [`568e73e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/568e73e0e1956d521e215a47d9700c97e455f200))

- **deps**: Bump github/codeql-action/init from 4.39.0 to 4.39.1
  ([#895](https://github.com/rajveer43/VeloxQuant-MLX/pull/895),
  [`e82bd32`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e82bd32a9200ffd2e8f2baf378e5537778b04db6))

- **deps-dev**: Bump undici from 7.30.0 to 7.30.1 in /docs-site
  ([#886](https://github.com/rajveer43/VeloxQuant-MLX/pull/886),
  [`6d702b3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6d702b3d21702365c7b948cc98d15c76f191fc82))


## v0.94.15 (2026-10-25)

### Bug Fixes

- **nestedkv**: Retained rows depended on prefill chunk size (#878)
  ([#880](https://github.com/rajveer43/VeloxQuant-MLX/pull/880),
  [`ed8921d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ed8921d2f248faf8fe9b2f370ef665ae14a563a1))

### Chores

- **landing**: Update Discord invite link on the landing page
  ([#881](https://github.com/rajveer43/VeloxQuant-MLX/pull/881),
  [`d5b020e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d5b020e5bcdcbead043d88289db696235cab5ba4))

### Performance Improvements

- **kvquant**: Level fit built [BH,N,L,D] tensors, ~1 ms/token prefill (#879)
  ([#882](https://github.com/rajveer43/VeloxQuant-MLX/pull/882),
  [`97e8d52`](https://github.com/rajveer43/VeloxQuant-MLX/commit/97e8d522997e46b6c8df29f6a14a8bf12d8d4aec))


## v0.94.14 (2026-10-22)

### Bug Fixes

- **keyformer**: Survivors re-rotated by the wrong angle and offset stalled at the budget (#871)
  ([#872](https://github.com/rajveer43/VeloxQuant-MLX/pull/872),
  [`13b7e19`](https://github.com/rajveer43/VeloxQuant-MLX/commit/13b7e199f1fa2dc5495ef2d9b967b54da8a2c34a))

### Chores

- **deps**: Bump actions/checkout from 4.4.0 to 7.0.1
  ([#868](https://github.com/rajveer43/VeloxQuant-MLX/pull/868),
  [`c56016e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c56016e09efe9cb8fa0b648a456b48bb3e2433b3))

- **deps**: Bump actions/download-artifact from 4.3.0 to 8.0.2
  ([#867](https://github.com/rajveer43/VeloxQuant-MLX/pull/867),
  [`9e4bdb8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9e4bdb80a6fded0fd66b1db2ab4ef696479436cf))

- **deps**: Bump actions/github-script from 7.1.0 to 9.0.0
  ([#869](https://github.com/rajveer43/VeloxQuant-MLX/pull/869),
  [`270eb0b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/270eb0b38bd9d5272f6aa81bd9456574a9a35a69))

- **deps**: Bump actions/setup-python from 5.6.0 to 7.0.0
  ([#866](https://github.com/rajveer43/VeloxQuant-MLX/pull/866),
  [`fb60c94`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fb60c94131be886d935dfd8cf42e1e7185a47739))

- **deps**: Bump actions/upload-artifact from 4.6.2 to 7.0.2
  ([#870](https://github.com/rajveer43/VeloxQuant-MLX/pull/870),
  [`0930e0e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0930e0edffeb4e1afa4acac48ec4b9782bfee812))

### Continuous Integration

- Pin workflow actions to commit SHAs (#848)
  ([#865](https://github.com/rajveer43/VeloxQuant-MLX/pull/865),
  [`b35742a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b35742aa8ff2c168c1335ef0078ced7bc46c58f0))

### Performance Improvements

- **gear**: Prefill SVD'd the whole residual block and built a full N x N U (#873)
  ([#874](https://github.com/rajveer43/VeloxQuant-MLX/pull/874),
  [`d25bcee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d25bcee60ab15a15c239115e88334272a4922dab))

- **svdq**: Prefill fit SVD'd the whole key block and built a full S x S U (#875)
  ([#876](https://github.com/rajveer43/VeloxQuant-MLX/pull/876),
  [`f0589f2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f0589f21d2c200f86893b4dcd2c775343d7c41df))


## v0.94.13 (2026-10-21)

### Bug Fixes

- **cache**: Kvtc re-encoded the whole history on every decode step (#841)
  ([#853](https://github.com/rajveer43/VeloxQuant-MLX/pull/853),
  [`8cd4bb4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8cd4bb40609e6d18c8361cf58dc996cda422225d))

- **rocketkv**: Retained rows depended on how prefill was chunked (#845)
  ([#857](https://github.com/rajveer43/VeloxQuant-MLX/pull/857),
  [`0e41fe1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0e41fe14f25846f2f71c65ae196e9e2b7715d663))

- **svdq**: Batch size > 1 raised an opaque broadcast error (#847)
  ([#859](https://github.com/rajveer43/VeloxQuant-MLX/pull/859),
  [`39da504`](https://github.com/rajveer43/VeloxQuant-MLX/commit/39da5043e5f7a447e7a27b6ce80b8e6d59357436))

### Chores

- **deps**: Bump certifi from 2026.5.20 to 2026.10.19 in /scripts
  ([#855](https://github.com/rajveer43/VeloxQuant-MLX/pull/855),
  [`918abb9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/918abb96c5ad8b872a1efd431a7e8c9567281438))

- **deps**: Bump pillow from 12.3.0 to 13.0.0 in /scripts
  ([#856](https://github.com/rajveer43/VeloxQuant-MLX/pull/856),
  [`6a324e0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6a324e08560fb8f0f22b46dd121a1b6f378c2e90))

### Documentation

- **snapkv**: Budget caps the prompt, not total length (#844)
  ([#858](https://github.com/rajveer43/VeloxQuant-MLX/pull/858),
  [`1353fad`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1353fadf2b1369f2eea0d9e21c36954d5482ab02))

### Performance Improvements

- **a2ats**: Decode ran a per-head selection and host sync for a one-token retrieval set (#846)
  ([#864](https://github.com/rajveer43/VeloxQuant-MLX/pull/864),
  [`81b460f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/81b460fac753012c5bd24e1ec8fda358c20ca63b))

- **age_tiered**: Decode re-quantized the whole history every step (#846)
  ([#863](https://github.com/rajveer43/VeloxQuant-MLX/pull/863),
  [`94bf76f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/94bf76f5023a7478bef3a4dca35a19bce4c3544a))

- **chunkkv**: Prefill ran full chunk-eviction machinery on every token (#846)
  ([#861](https://github.com/rajveer43/VeloxQuant-MLX/pull/861),
  [`9596ef9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9596ef9c3aa7a1da84a55f110ecf3bb118d1369a))

- **curdkv**: Leverage scores used a per-token SVD that dominated prefill (#842)
  ([#854](https://github.com/rajveer43/VeloxQuant-MLX/pull/854),
  [`feadf08`](https://github.com/rajveer43/VeloxQuant-MLX/commit/feadf0881ec9b3a25251250bf10acc8e086a9e71))

- **palu**: Prefill fit SVD'd the whole token block for a D x D result (#846)
  ([#862](https://github.com/rajveer43/VeloxQuant-MLX/pull/862),
  [`f2328b0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f2328b082e97f03f3d2383fe0a5db3b777f18daf))

- **pyramidkv**: Reference eviction synced to the host per evicted token (#846)
  ([#860](https://github.com/rajveer43/VeloxQuant-MLX/pull/860),
  [`e4bcc61`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e4bcc61db5f8de653ed633fec74280681e479c0e))


## v0.94.12 (2026-10-21)

### Bug Fixes

- **cache**: Pyramidkv/squeeze evicted the token they had just received (#839)
  ([#849](https://github.com/rajveer43/VeloxQuant-MLX/pull/849),
  [`fdfdce8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fdfdce8d2e046eca71c90bb3eb0fc68c5735a22b))

- **cache**: Pyramidkv/squeeze reported the retained row count as offset (#389)
  ([#850](https://github.com/rajveer43/VeloxQuant-MLX/pull/850),
  [`775e778`](https://github.com/rajveer43/VeloxQuant-MLX/commit/775e7781ee323e02c20d697698ea2bcff2cdf80b))

- **cache**: Snapkv/nestedkv accepted a budget that left nothing evictable (#843)
  ([#852](https://github.com/rajveer43/VeloxQuant-MLX/pull/852),
  [`48ba108`](https://github.com/rajveer43/VeloxQuant-MLX/commit/48ba1081433cfa353ce69255d6e8a521e826a906))

- **cache**: Svdq/palu/kvtc/xkv froze a basis fit on a single row (#840)
  ([#851](https://github.com/rajveer43/VeloxQuant-MLX/pull/851),
  [`9bfd16a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9bfd16a427a0eeeb6043992bf2a9d79fd7acf7b0))


## v0.94.11 (2026-10-20)

### Bug Fixes

- **benchmarks**: Cacheroute benchmark compared planned load to realized load and over-counted hits
  ([#829](https://github.com/rajveer43/VeloxQuant-MLX/pull/829),
  [`cd2ac97`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cd2ac978cb15b0d479db892032b449f9baf1e1ba))

- **benchmarks**: Rabitq benchmark overstated compression (16x vs ~9x measured)
  ([#830](https://github.com/rajveer43/VeloxQuant-MLX/pull/830),
  [`128a550`](https://github.com/rajveer43/VeloxQuant-MLX/commit/128a550af9f19116f9f4831cf9b21970b0c5b112))

- **benchmarks**: Workload replay crashed by default and merged separate requests
  ([#828](https://github.com/rajveer43/VeloxQuant-MLX/pull/828),
  [`735b239`](https://github.com/rajveer43/VeloxQuant-MLX/commit/735b239ecc9d9957a300b259136cf80a63dc663b))

- **cache**: Snapkv dropped earlier rows when an S==1 call preceded an S>1 call
  ([#834](https://github.com/rajveer43/VeloxQuant-MLX/pull/834),
  [`ca3fc37`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ca3fc377baa0ba5bd78262c39987f87e96bfc24e))

- **cache**: Streaming_llm window_size<=0 silently disabled eviction
  ([#835](https://github.com/rajveer43/VeloxQuant-MLX/pull/835),
  [`8b360d5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8b360d5e2ef7c9800fa0a026b0b05c8e9df976cd))

- **cache**: TurboQuantKVCache quantized un-normalised keys and crashed on bf16
  ([#833](https://github.com/rajveer43/VeloxQuant-MLX/pull/833),
  [`a6ba90b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a6ba90b16bea586b3502f61a63c6bab581f391a9))

- **ci**: Copyright-watch showed no reason when the Resend alert failed
  ([#837](https://github.com/rajveer43/VeloxQuant-MLX/pull/837),
  [`41e5b48`](https://github.com/rajveer43/VeloxQuant-MLX/commit/41e5b48c7cb3c255677a26f4daa15cd336420436))

- **docs**: Maturity badge markers were HTML comments, breaking the Docusaurus (MDX) build
  ([#832](https://github.com/rajveer43/VeloxQuant-MLX/pull/832),
  [`7b1bc18`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7b1bc180df83038a2e165f473ca36261ca80e4d8))

- **math**: Polar_angle_pdf crashed on NumPy 1.x (np.trapezoid is 2.0+)
  ([#826](https://github.com/rajveer43/VeloxQuant-MLX/pull/826),
  [`f5fd6c1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f5fd6c1f52323bae43b5e46b553118523d2f792e))

- **profiling**: Profile multimodal configs via text_config
  ([#827](https://github.com/rajveer43/VeloxQuant-MLX/pull/827),
  [`01ccec5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/01ccec5578c1087e6ea5a655b9a14760117933db))

- **tests**: Skip rabitq benchmark test when matplotlib is missing
  ([#836](https://github.com/rajveer43/VeloxQuant-MLX/pull/836),
  [`8a5d73a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8a5d73a0400b0329def917fb2acf10f5e02e6f21))

### Chores

- **deps**: Bump aiohttp from 3.14.3 to 3.14.4 in /scripts
  ([#838](https://github.com/rajveer43/VeloxQuant-MLX/pull/838),
  [`5480600`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5480600b32b3bd8cd6fb384b1921dcbe8608321d))

- **landing**: Remove the LinkedIn badge from the site footer
  ([#831](https://github.com/rajveer43/VeloxQuant-MLX/pull/831),
  [`c9081c2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c9081c23bbd43e4b16e4bed674089b6a8a82e63f))


## v0.94.10 (2026-10-16)

### Bug Fixes

- **cache**: AnchorKV crashed when the first call was a single token
  ([#805](https://github.com/rajveer43/VeloxQuant-MLX/pull/805),
  [`178bb14`](https://github.com/rajveer43/VeloxQuant-MLX/commit/178bb14b0d46acc8a3ffe1f9329f8198b5190869))

- **cache**: ChunkKV returned float32 for bfloat16 input after the first call
  ([#806](https://github.com/rajveer43/VeloxQuant-MLX/pull/806),
  [`30315c9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/30315c9ed0848b301ef44aae7ce69b5a7d17a6ec))

- **cache**: PALU silently dropped batch rows beyond the first
  ([#807](https://github.com/rajveer43/VeloxQuant-MLX/pull/807),
  [`d369620`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d3696200ede947c810a2dd0c895c09eb1f9a3752))

- **codebooks**: Adaptive codebook observe() crashed on bfloat16 input
  ([#808](https://github.com/rajveer43/VeloxQuant-MLX/pull/808),
  [`3672b2a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3672b2a83b19c02a5a0eac98d75247637e241e13))

- **integration**: Don't install the Mistral template on tokenizers with no chat template
  ([#811](https://github.com/rajveer43/VeloxQuant-MLX/pull/811),
  [`d21ccae`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d21ccaecfe4a9f3365d3eabc6267e0a737647a83))

- **math**: Lloyd-Max under-converged and mis-integrated cells at high bit widths
  ([#802](https://github.com/rajveer43/VeloxQuant-MLX/pull/802),
  [`fe5b4d8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fe5b4d81f959e0ae03b67fc233eb689ed22cb186))

- **memory**: Failed allocate left a phantom active owner in the block pool
  ([#812](https://github.com/rajveer43/VeloxQuant-MLX/pull/812),
  [`cc3b1f7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cc3b1f76c2e29a98cf38cd7ecd338c8eb6502974))

- **memory**: Odd n_blocks silently dropped a block when separate_kv is on
  ([#813](https://github.com/rajveer43/VeloxQuant-MLX/pull/813),
  [`a87c164`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a87c164664428d48591dfee079ac59d40820a024))

- **memory**: PoolBackedKVCache crashed on deepcopy (mlx_lm LRUPromptCache)
  ([#803](https://github.com/rajveer43/VeloxQuant-MLX/pull/803),
  [`d505e59`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d505e59498b38ab95ae3a94f817b5047c58cb132))

- **metal**: Qjl_encode segfaulted on an empty batch
  ([#810](https://github.com/rajveer43/VeloxQuant-MLX/pull/810),
  [`0308885`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0308885c00d7545a0115d86a9adcfb47c16b724d))

- **rabitq**: Fit/encode/search crashed on bfloat16 input
  ([#809](https://github.com/rajveer43/VeloxQuant-MLX/pull/809),
  [`fa79f0a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fa79f0ab6d8b051098eb6ca2aae3fbfd993a7380))

- **spectral**: All-zero vectors decoded to non-zero output
  ([#815](https://github.com/rajveer43/VeloxQuant-MLX/pull/815),
  [`579441a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/579441a633a34347d53b6a124de2b000e8a30a36))

- **spectral**: Participation ratio and water-fill broke on small-scale data
  ([#804](https://github.com/rajveer43/VeloxQuant-MLX/pull/804),
  [`378fb39`](https://github.com/rajveer43/VeloxQuant-MLX/commit/378fb39976b0510c22ea1230e22d844926634df3))

- **transfer**: Transfer_cache destroyed an in-memory mapper's weights
  ([#816](https://github.com/rajveer43/VeloxQuant-MLX/pull/816),
  [`0641f83`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0641f83169ff36025a6c9972ae269f87f66a5a2b))

- **weight**: All-zero weight rows dequantized to non-zero output
  ([#814](https://github.com/rajveer43/VeloxQuant-MLX/pull/814),
  [`624bf75`](https://github.com/rajveer43/VeloxQuant-MLX/commit/624bf7529300c134328899ebf9529e5f97401c27))


## v0.94.9 (2026-10-16)

### Bug Fixes

- **handlers**: OutlierSplitHandler decode crashed on bfloat16 input
  ([#801](https://github.com/rajveer43/VeloxQuant-MLX/pull/801),
  [`f8b17ac`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f8b17ac06d31cf54e3ee343c219bf8f9ebfcff03))


## v0.94.8 (2026-10-16)

### Bug Fixes

- **metal**: Reject inputs three kernel wrappers silently mishandled
  ([#800](https://github.com/rajveer43/VeloxQuant-MLX/pull/800),
  [`1a7998f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1a7998f293c695c63d84e4ca097d633441128445))


## v0.94.7 (2026-10-16)

### Bug Fixes

- **planning**: Probe methods promoted into the ranking after a serve-tier drop
  ([#799](https://github.com/rajveer43/VeloxQuant-MLX/pull/799),
  [`4ed296e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4ed296e08cdf3b4b94d8e6ae7fefd4359d94305c))

- **profiling**: Copy/deepcopy of a cache profiler raised RecursionError
  ([#798](https://github.com/rajveer43/VeloxQuant-MLX/pull/798),
  [`2fa42b3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2fa42b3d2539f41d14961b05720ed6b3bab1d8da))


## v0.94.6 (2026-10-15)

### Bug Fixes

- **core**: EncodedVector.memory_bytes mis-sized dtypes missing from its table
  ([#797](https://github.com/rajveer43/VeloxQuant-MLX/pull/797),
  [`101a75c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/101a75c8abf43461a6e0a67a81c4ee7b5f9bccfb))

- **integration**: Mistral template rejected an empty initial system message
  ([#796](https://github.com/rajveer43/VeloxQuant-MLX/pull/796),
  [`779fc81`](https://github.com/rajveer43/VeloxQuant-MLX/commit/779fc814ceccac9046476944b59608663d9c1492))

- **math**: Lloyd-Max left dead centroids at the support edges for narrow PDFs
  ([#795](https://github.com/rajveer43/VeloxQuant-MLX/pull/795),
  [`b992c65`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b992c6513d5327f5211083d0d8d294663858a517))


## v0.94.5 (2026-10-15)

### Bug Fixes

- **ratequant**: Isolate calibration prompts so they don't share a KV cache
  ([#794](https://github.com/rajveer43/VeloxQuant-MLX/pull/794),
  [`bfd6df6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bfd6df61d31f0d6ae0142d8eda801aae844def01))


## v0.94.4 (2026-10-14)

### Bug Fixes

- **artifacts**: Saved .npy artifacts were created 0600 instead of honouring umask
  ([#793](https://github.com/rajveer43/VeloxQuant-MLX/pull/793),
  [`4f8a376`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4f8a37604c871a794fe6ac74f76ff0a8e7b72e6a))


## v0.94.3 (2026-10-14)

### Bug Fixes

- **recommend**: 1B advice no longer says to switch to the recommended method; validate
  model_class/chip ([#792](https://github.com/rajveer43/VeloxQuant-MLX/pull/792),
  [`1e7a5ab`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1e7a5ab3c4f1d6a776e6cd5b309549cd204ea12f))


## v0.94.2 (2026-10-13)

### Bug Fixes

- **transfer**: Make unload_after actually free disk-backed mapper weights
  ([#791](https://github.com/rajveer43/VeloxQuant-MLX/pull/791),
  [`6d58cc5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6d58cc59ce75698c924199d4772cdc5abae8ac83))


## v0.94.1 (2026-10-12)

### Bug Fixes

- **panel**: Reject cross-site requests, answer malformed input, stop orphaning the server
  ([#790](https://github.com/rajveer43/VeloxQuant-MLX/pull/790),
  [`0f24a51`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0f24a512ce5de090ac2fd8d7e4926e92b30ae2f5))


## v0.94.0 (2026-10-10)

### Features

- **metal**: Fused rvq_unpack_decode kernel for the packed turboquant_rvq key cache
  ([#789](https://github.com/rajveer43/VeloxQuant-MLX/pull/789),
  [`bd90f39`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bd90f39eca98b2499cb700d367e9b8500f8e71be))


## v0.93.0 (2026-10-09)

### Features

- **registry**: Add per-method maturity labels and docs badges (#782)
  ([#788](https://github.com/rajveer43/VeloxQuant-MLX/pull/788),
  [`b17897b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b17897b8de2beb6ae35bd8d3dab6a70fe2079650))


## v0.92.9 (2026-10-08)

### Bug Fixes

- **palu**: Roll back byte accounting on trim()
  ([`491bd3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/491bd3f647e6217cafd4a8b5adc5aaf5e370e847))


## v0.92.8 (2026-10-08)

### Bug Fixes

- **polar,qjl**: Report bytes actually held in memory_bytes() (#773)
  ([#778](https://github.com/rajveer43/VeloxQuant-MLX/pull/778),
  [`b0266c3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b0266c3d23f923e222db39865f7df36f5b48a430))


## v0.92.7 (2026-10-07)

### Bug Fixes

- **comm_vq**: Remove dead commuting projection; correct docs (#756)
  ([#779](https://github.com/rajveer43/VeloxQuant-MLX/pull/779),
  [`60e556d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/60e556da3d269dc32edfa10681844eebce905593))

- **gear**: Charge fp16 bytes for unquantized values
  ([#776](https://github.com/rajveer43/VeloxQuant-MLX/pull/776),
  [`5c44a23`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5c44a23f8930f87ee2cc4398d05ea35d93aac828))

- **gear**: Charge fp16 bytes for unquantized values (#771)
  ([#776](https://github.com/rajveer43/VeloxQuant-MLX/pull/776),
  [`5c44a23`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5c44a23f8930f87ee2cc4398d05ea35d93aac828))

- **gear**: Charge fp16 for single-token key decode, which is stored exactly (#770)
  ([#781](https://github.com/rajveer43/VeloxQuant-MLX/pull/781),
  [`cba4242`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cba4242153f8b443ffe8d863f7e1fee41fba01d9))

- **gear**: Roll back byte counters and error stats on trim() (#769)
  ([#775](https://github.com/rajveer43/VeloxQuant-MLX/pull/775),
  [`02fde50`](https://github.com/rajveer43/VeloxQuant-MLX/commit/02fde50ebb621e62039abaf7b13c54f94d71131d))

- **qjl,polar**: Reject multi-row append_key/append_value instead of corrupting (#772)
  ([#777](https://github.com/rajveer43/VeloxQuant-MLX/pull/777),
  [`60dcd96`](https://github.com/rajveer43/VeloxQuant-MLX/commit/60dcd96881620619f0b63edec5b0c82868f21675))

### Documentation

- **qjl**: Document noisy m=d default; repr uses live length
  ([#774](https://github.com/rajveer43/VeloxQuant-MLX/pull/774),
  [`90c21f5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/90c21f5ffa1af48f65a6a29031ce43933e43b129))

### Testing

- **gear**: Update values-off test for fp16 byte charge
  ([#776](https://github.com/rajveer43/VeloxQuant-MLX/pull/776),
  [`5c44a23`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5c44a23f8930f87ee2cc4398d05ea35d93aac828))


## v0.92.6 (2026-10-07)

### Bug Fixes

- **comm_vq**: Chunk encode() over rows so it no longer needs N*K*sub_dim fp32 (#754)
  ([#760](https://github.com/rajveer43/VeloxQuant-MLX/pull/760),
  [`ddbaa16`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ddbaa1624565cb23e06951f2b62fbee4a67bb9ff))

- **comm_vq**: Fit() input validation, max_samples-aware warning, bf16 input
  ([#761](https://github.com/rajveer43/VeloxQuant-MLX/pull/761),
  [`6b82595`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6b8259589deeac2596fbbbdd7bc3cba9b9691adf))

- **comm_vq**: Fit() no longer crashes with fewer calibration vectors than codebook entries
  ([#761](https://github.com/rajveer43/VeloxQuant-MLX/pull/761),
  [`6b82595`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6b8259589deeac2596fbbbdd7bc3cba9b9691adf))

- **comm_vq**: Fit() works (with a warning) when calibration vectors < 2**b (#755)
  ([#761](https://github.com/rajveer43/VeloxQuant-MLX/pull/761),
  [`6b82595`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6b8259589deeac2596fbbbdd7bc3cba9b9691adf))

- **rvq**: Key norms no longer overflow fp16 (#747)
  ([#758](https://github.com/rajveer43/VeloxQuant-MLX/pull/758),
  [`87f1fc6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/87f1fc62a2f49be4f02000ff69ebcfdcf2be8962))

- **rvq**: Store key norms as bf16 so fp16 keys with ||k|| > 65504 stay finite
  ([#758](https://github.com/rajveer43/VeloxQuant-MLX/pull/758),
  [`87f1fc6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/87f1fc62a2f49be4f02000ff69ebcfdcf2be8962))

- **rvq**: Trim() rolls back byte accounting; from_state() sets keys=None (#748)
  ([#763](https://github.com/rajveer43/VeloxQuant-MLX/pull/763),
  [`5e7bbac`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5e7bbacd3d0fc18175e06f2e12ab117da095da97))

- **vecinfer**: Grow fused index buffers instead of capping at 8192 tokens (#757)
  ([#764](https://github.com/rajveer43/VeloxQuant-MLX/pull/764),
  [`d23cb5d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d23cb5da4ef02d9086df3ab27df8dba2f5291327))

- **vecinfer**: Keep fused index buffers and accounting in step with trim() (#752)
  ([#759](https://github.com/rajveer43/VeloxQuant-MLX/pull/759),
  [`b582135`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b582135939e4e684087caf796413d545803dff90))

- **vecinfer**: Nbytes counts every live buffer in fused stash mode (#753)
  ([#762](https://github.com/rajveer43/VeloxQuant-MLX/pull/762),
  [`fc95818`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fc958188aa76169285b17c9d78476c7a61f1282e))

- **vecinfer**: Reject non-power-of-2 head_dim with a clear config error (#751)
  ([#765](https://github.com/rajveer43/VeloxQuant-MLX/pull/765),
  [`1a947ad`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1a947ad32ddcab30f3d900e64b952a91b99fe51d))

- **vecinfer**: Warn when built without codebooks (random N(0,1) fallback) (#750)
  ([#767](https://github.com/rajveer43/VeloxQuant-MLX/pull/767),
  [`d245be4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d245be49249e38f64cd6d26434cccf2961990faf))

### Chores

- **deps**: Bump compression from 1.8.1 to 1.8.2 in /docs-site
  ([#743](https://github.com/rajveer43/VeloxQuant-MLX/pull/743),
  [`09831bc`](https://github.com/rajveer43/VeloxQuant-MLX/commit/09831bc4def76490aa54e39f764db32ea9d0d862))

- **deps**: Bump fsspec from 2026.4.0 to 2026.6.0 in /scripts
  ([#741](https://github.com/rajveer43/VeloxQuant-MLX/pull/741),
  [`41bdc8e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/41bdc8e61dce00c727bf8635dca089d2ce347db4))

- **deps**: Bump multidict from 6.7.1 to 6.9.1 in /scripts
  ([#742](https://github.com/rajveer43/VeloxQuant-MLX/pull/742),
  [`84abc3d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/84abc3ddc9b6be8dc18efce4b106c8f0e067138e))

- **deps**: Bump proxy-addr from 2.0.7 to 2.0.8 in /docs-site
  ([#745](https://github.com/rajveer43/VeloxQuant-MLX/pull/745),
  [`1956ffb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1956ffb3e660594910f145e8cfdac0e9aa9cfb2b))

- **deps**: Bump shell-quote from 1.10.0 to 1.12.0 in /docs-site
  ([#744](https://github.com/rajveer43/VeloxQuant-MLX/pull/744),
  [`81c4b5b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/81c4b5b88051ac8095aea500f6b19c76f7bea6b9))

- **deps**: Bump source-map-js from 1.2.1 to 1.2.2 in /docs-site
  ([#746](https://github.com/rajveer43/VeloxQuant-MLX/pull/746),
  [`cbf7c7b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cbf7c7bd60f6e4469ffee05fc3934d028b3ffab9))

### Documentation

- **comm_vq**: Describe it as product VQ; add stored_compression_ratio (#756)
  ([#768](https://github.com/rajveer43/VeloxQuant-MLX/pull/768),
  [`bcc1dc0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bcc1dc06587ad4cd6db9e70ba4bdd2a243fd670a))

- **rvq**: Mark fused RVQ attend kernel as a prototype; reject empty KV (#749)
  ([#766](https://github.com/rajveer43/VeloxQuant-MLX/pull/766),
  [`c6fedfa`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c6fedfa209d2e56e52cd93478fbbf077e72daad3))

### Performance Improvements

- **rvq**: Fuse fp16 norm handling with mx.compile; test all key dtypes
  ([#758](https://github.com/rajveer43/VeloxQuant-MLX/pull/758),
  [`87f1fc6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/87f1fc62a2f49be4f02000ff69ebcfdcf2be8962))


## v0.92.5 (2026-10-06)

### Bug Fixes

- **kivi**: Reject non-finite input in KIVIQuantizer.encode (#735)
  ([#740](https://github.com/rajveer43/VeloxQuant-MLX/pull/740),
  [`281ea18`](https://github.com/rajveer43/VeloxQuant-MLX/commit/281ea18815cd239ca6174cca225f23444edc1bc2))

- **kvquant**: Charge key level table once per fit, not every decode step (#732)
  ([#737](https://github.com/rajveer43/VeloxQuant-MLX/pull/737),
  [`cf426a2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cf426a22148e8f2d49d2a43553114a30a31127d2))

- **kvquant**: Don't fit key NUQ levels from a single token (#731)
  ([#736](https://github.com/rajveer43/VeloxQuant-MLX/pull/736),
  [`be96fa8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/be96fa891a43e8c0c34ac6878035c74aa275df3b))

- **kvquant**: Keep levels, sink and accounting state in step with trim() (#733)
  ([#739](https://github.com/rajveer43/VeloxQuant-MLX/pull/739),
  [`51952c3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/51952c3113f2cfdf7143124143bce98aa59110d3))

- **skvq**: Make skvq_max_ctx opt-in so default config doesn't crash past 8192 tokens (#734)
  ([#738](https://github.com/rajveer43/VeloxQuant-MLX/pull/738),
  [`408b539`](https://github.com/rajveer43/VeloxQuant-MLX/commit/408b53995a8cc863b9cdbe5477696a41b8d231e9))


## v0.92.4 (2026-10-05)

### Bug Fixes

- **a2ats**: Support Llama 3.x scaled RoPE in key de-rotation
  ([#730](https://github.com/rajveer43/VeloxQuant-MLX/pull/730),
  [`0b0d23c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0b0d23c408b8ab4803de088083af4a4f02614c97))

### Chores

- **deps**: Bump datasets from 5.0.0 to 5.0.1 in /scripts
  ([#729](https://github.com/rajveer43/VeloxQuant-MLX/pull/729),
  [`3ab6e04`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3ab6e04a0f6a41637cae31bc563f9aa7c693139d))

### Performance Improvements

- **metal**: One thread per sub-vector in vecinfer value encode+decode
  ([#728](https://github.com/rajveer43/VeloxQuant-MLX/pull/728),
  [`08cb293`](https://github.com/rajveer43/VeloxQuant-MLX/commit/08cb2932464966e7226dca3bf33986c80c358bb1))


## v0.92.3 (2026-10-03)

### Bug Fixes

- **amc**: Quantize MID/LOW tiers per token across kept channels (#626)
  ([#686](https://github.com/rajveer43/VeloxQuant-MLX/pull/686),
  [`d4c3362`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d4c3362ba33a29193c237d693ec24f5336680bb3))

- **artifacts**: Store codebooks as fp32 so cold and warm stores encode identically (#659)
  ([#713](https://github.com/rajveer43/VeloxQuant-MLX/pull/713),
  [`6fd530f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6fd530f69ea456bd3e4879b99f0db6c7ce1d3148))

- **artifacts**: Unique temp files for NpyArtifactStore saves across processes (#634)
  ([#717](https://github.com/rajveer43/VeloxQuant-MLX/pull/717),
  [`4a99b0b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4a99b0b2ffec6a2b9ec8e0d6ee0ca578afb55354))

- **benchmarks**: Keep per-chip records, distinguish unmeasured memory, skip corrupt matches (#639)
  ([#696](https://github.com/rajveer43/VeloxQuant-MLX/pull/696),
  [`a5a2972`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a5a2972b58746eabd4062a329620d71d38526696))

- **benchmarks**: Perplexity runs through the KV cache; latency counts streamed tokens (#660)
  ([#714](https://github.com/rajveer43/VeloxQuant-MLX/pull/714),
  [`c1518e2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c1518e2af4516dcd9dfd4c1d7ff862593ea6b3f9))

- **cache**: Options= no longer flips snap_batched_scoring; explicit flat kwargs always win (#662)
  ([#716](https://github.com/rajveer43/VeloxQuant-MLX/pull/716),
  [`8b7fbaf`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8b7fbaf331f574232d0c8eb89af961ce4b75750f))

- **cache**: Svdq/kitty/adakv/cachegen/xkv/kvtc/nestedkv return K/V in the input dtype (#622)
  ([#719](https://github.com/rajveer43/VeloxQuant-MLX/pull/719),
  [`d31fd81`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d31fd816da071deb74bb7fb3c32e5069eb6d7227))

- **chunkkv**: Reject chunk_size > budget when n_sink=0 at init (#654)
  ([#710](https://github.com/rajveer43/VeloxQuant-MLX/pull/710),
  [`4ea2027`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4ea202716ccbc6b54a9138ed18642e3fdcd34f60))

- **cli**: Estimate-memory --model-config no longer overridden by flag defaults (#627)
  ([#718](https://github.com/rajveer43/VeloxQuant-MLX/pull/718),
  [`5430f7f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5430f7f9f3399763fbfaff417a8b3e0454d57c6c))

- **cli**: Make profile --set reuse serve's parse_overrides (#637)
  ([#694](https://github.com/rajveer43/VeloxQuant-MLX/pull/694),
  [`983c00e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/983c00e86e144d43514fbba59d144bf4633914ec))

- **config**: Include KV-head count in WorkloadSpec.fp16_kv_bytes (#631)
  ([#690](https://github.com/rajveer43/VeloxQuant-MLX/pull/690),
  [`8fb83c7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8fb83c7087ce8683cd41373579008ccbffa556d2))

- **handlers**: Make OutlierSplitHandler round-trip mx and np inputs (#636)
  ([#693](https://github.com/rajveer43/VeloxQuant-MLX/pull/693),
  [`059add2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/059add2cda16202c86f6bb37a2a70c8d751a3e93))

- **kvtc_dp**: Make dp_allocate_bits invariant under uniform variance scaling (#658)
  ([#712](https://github.com/rajveer43/VeloxQuant-MLX/pull/712),
  [`a596f39`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a596f3981bb011dfb5383ca48fed641736ecbf2b))

- **landing**: Escape benchmark caption, source and chart labels before innerHTML (CodeQL
  js/xss-through-dom #11) ([#723](https://github.com/rajveer43/VeloxQuant-MLX/pull/723),
  [`e2c8590`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e2c8590a4527f797894bc1dfaaba2d0a30e19c37))

- **memory**: Report real buffer bytes in resident_bytes; zero len on reset (#647)
  ([#703](https://github.com/rajveer43/VeloxQuant-MLX/pull/703),
  [`60f15b4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/60f15b461df6e0b406063d42f83987b1fbaea7a6))

- **metal**: Clamp snapkv gather indices to the group's rows
  ([#725](https://github.com/rajveer43/VeloxQuant-MLX/pull/725),
  [`729ad13`](https://github.com/rajveer43/VeloxQuant-MLX/commit/729ad1352ac328413c358fc8d8f8c8a0832fc0f5))

- **metal**: Clamp vecinfer dequant codes to the codebook
  ([#727](https://github.com/rajveer43/VeloxQuant-MLX/pull/727),
  [`c5c76e9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c5c76e9f154385094145d143ea3b9c1901c156bd))

- **metal**: H2o/keyformer eviction no longer uses index -1 with no candidate (#650)
  ([#706](https://github.com/rajveer43/VeloxQuant-MLX/pull/706),
  [`e03bc9a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e03bc9afdd350c9cccf654c831ee2a926d47e426))

- **metal**: Round RVQ residual to fp16 in fused quant+pack kernel
  ([#726](https://github.com/rajveer43/VeloxQuant-MLX/pull/726),
  [`aac63cb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/aac63cb05a57b63a2d2a420c0f8f685dab1f5030))

- **nsnquant**: Include n_samples and iters in the codebook cache key (#653)
  ([#709](https://github.com/rajveer43/VeloxQuant-MLX/pull/709),
  [`704fc40`](https://github.com/rajveer43/VeloxQuant-MLX/commit/704fc40d0135cd3d5fdf06eb2ccc02cf5248d2ab))

- **planning**: Bound the memory budget by Metal's working-set limit (#630)
  ([#689](https://github.com/rajveer43/VeloxQuant-MLX/pull/689),
  [`7751d24`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7751d24dae70ff124d063a742f43d51ec33d5827))

- **planning**: Read the token budget from the method table for retention (#648)
  ([#704](https://github.com/rajveer43/VeloxQuant-MLX/pull/704),
  [`ae5ace8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ae5ace8a7ecd20dcd3976d89470aacedc85af551))

- **polar**: Clip level>=2 angles to [0, pi/2] instead of folding (#657)
  ([#711](https://github.com/rajveer43/VeloxQuant-MLX/pull/711),
  [`9e743f5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9e743f535c73a99bc43a7fcdc1a11ca30ac86793))

- **prefix-cache**: NOT_TRIMMABLE notice no longer claims exact repeats are reused (#661)
  ([#715](https://github.com/rajveer43/VeloxQuant-MLX/pull/715),
  [`9b26223`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9b26223fcacb277635654b20d7da6b7ae0af8520))

- **profiling**: Count K+V and all heads in the fp16 compression baseline (#628)
  ([#687](https://github.com/rajveer43/VeloxQuant-MLX/pull/687),
  [`b3ca084`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b3ca084e0f516ff760942234ace9ad1f7ff5947d))

- **profiling**: Stop counting each token once per layer in total_tokens (#629)
  ([#688](https://github.com/rajveer43/VeloxQuant-MLX/pull/688),
  [`829febc`](https://github.com/rajveer43/VeloxQuant-MLX/commit/829febc1fba4074b329eefd002cb737536102005))

- **qfilters**: Metal eviction breaks ties toward high indices and returns raw scores (#649)
  ([#705](https://github.com/rajveer43/VeloxQuant-MLX/pull/705),
  [`afe2043`](https://github.com/rajveer43/VeloxQuant-MLX/commit/afe2043f39e503e5e3d0c2dfaadccbc33e34e905))

- **quantizers**: Derive RVQ default residual scale from MSE variance (#625)
  ([#685](https://github.com/rajveer43/VeloxQuant-MLX/pull/685),
  [`2b2060b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2b2060ba43142c1a71f5632dd426c99e0e15546d))

- **rabitq**: Count per-key metadata in compression_ratio (#640)
  ([#697](https://github.com/rajveer43/VeloxQuant-MLX/pull/697),
  [`84e7327`](https://github.com/rajveer43/VeloxQuant-MLX/commit/84e732793154682094a0d8f3ad2e14b19e4cdfae))

- **recommend**: Model key-only ratios and streaming window in KV estimate (#638)
  ([#695](https://github.com/rajveer43/VeloxQuant-MLX/pull/695),
  [`fedb339`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fedb3394f4b6501306b395173dcfe3d94935fced))

- **recommend**: Only recommend registered, servable methods (#632)
  ([#691](https://github.com/rajveer43/VeloxQuant-MLX/pull/691),
  [`28e267d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/28e267d7d5d14eb6f2405698affbc56de901556d))

- **routing**: Charge the clamped shard count at CacheRoute admission (#646)
  ([#702](https://github.com/rajveer43/VeloxQuant-MLX/pull/702),
  [`6e87361`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6e873616f4a7aeea868e8903ced9003960e514f2))

- **routing**: Decay RateEstimator by global time so it measures arrival rate (#645)
  ([#701](https://github.com/rajveer43/VeloxQuant-MLX/pull/701),
  [`76470a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/76470a67ecc16f1575ee885c06e9fb6e5d3ee1b2))

- **spectral**: Sample every KV head during calibration (#643)
  ([#699](https://github.com/rajveer43/VeloxQuant-MLX/pull/699),
  [`16dc4d5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/16dc4d54aa548bf3707834a7b3a0d81c9938b9d0))

- **spectral**: Validate cached rotations against the model before reuse (#644)
  ([#700](https://github.com/rajveer43/VeloxQuant-MLX/pull/700),
  [`60117ad`](https://github.com/rajveer43/VeloxQuant-MLX/commit/60117ad73c91320c27d80d6366fc61993bb111f3))

- **tests**: Skip model_kv_benchmark tests without matplotlib
  ([#724](https://github.com/rajveer43/VeloxQuant-MLX/pull/724),
  [`9f1ceb2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9f1ceb2a5eb4170b97464b6f9b4865b6d7c4fbc2))

- **ui**: Normalise static path with os.path containment check (CodeQL py/path-injection #14)
  ([#722](https://github.com/rajveer43/VeloxQuant-MLX/pull/722),
  [`d90fc89`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d90fc895a6fce59c3fb2794e9ae82232eb1dbdb2))

- **ui**: Use a monotonic cursor for panel log polling (#635)
  ([#692](https://github.com/rajveer43/VeloxQuant-MLX/pull/692),
  [`e6ea8ed`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e6ea8ed109443f94dee5f79938435d9775885ad6))

- **vecinfer**: Metal key path averages smooth rows like the MLX twin (#651)
  ([#707](https://github.com/rajveer43/VeloxQuant-MLX/pull/707),
  [`fe7cdcc`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fe7cdcc9bd853e5b450bbb20067bc6f2ecf9df96))

- **zipcache**: Default zipcache_bytes group_size to the state's (#641)
  ([#698](https://github.com/rajveer43/VeloxQuant-MLX/pull/698),
  [`18f6cb4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/18f6cb495217c39cc7a48a152081e60cfc892d41))

### Code Style

- **tests**: Ruff-format two test files
  ([#724](https://github.com/rajveer43/VeloxQuant-MLX/pull/724),
  [`9f1ceb2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9f1ceb2a5eb4170b97464b6f9b4865b6d7c4fbc2))

### Documentation

- Copyright year is 2026 (first commit is 2026)
  ([#721](https://github.com/rajveer43/VeloxQuant-MLX/pull/721),
  [`bc1f5b0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bc1f5b004570e6c27b4c6e209b13dcb880937e24))

- **evict**: H2O/Keyformer Metal path matches the MLX twin to 1 fp16 ULP, not bit-for-bit (#652)
  ([#708](https://github.com/rajveer43/VeloxQuant-MLX/pull/708),
  [`6de2ba3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6de2ba32830c9efa81c63459a284859e8c3cd4ca))

### Testing

- **cache**: Don't depend on CPython's exact empty-max() wording (#598)
  ([#720](https://github.com/rajveer43/VeloxQuant-MLX/pull/720),
  [`3ad1712`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3ad1712ece78ada4ec274305aa7b6dd24b965c66))


## v0.92.2 (2026-10-02)

### Bug Fixes

- **metal**: Accumulate Q.K^T in fp32 in flash/rabitq prefill kernels (#624)
  ([#684](https://github.com/rajveer43/VeloxQuant-MLX/pull/684),
  [`044bb4b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/044bb4b24a0a7526c507aa1b4e2787b6d9294e07))


## v0.92.1 (2026-10-01)

### Bug Fixes

- **cache**: Roll back quantization frontier and stats on trim() (#623)
  ([#683](https://github.com/rajveer43/VeloxQuant-MLX/pull/683),
  [`94d0742`](https://github.com/rajveer43/VeloxQuant-MLX/commit/94d0742ea08f89037f2ad7a7848eea92adb6d6a6))


## v0.92.0 (2026-10-01)

### Bug Fixes

- Harden system prompt server integration
  ([#671](https://github.com/rajveer43/VeloxQuant-MLX/pull/671),
  [`ec73c70`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ec73c7055cb223fba78f93db699c7c8dd047b922))

- **a2ats**: De-rotate incoming keys before quantization (#613)
  ([#669](https://github.com/rajveer43/VeloxQuant-MLX/pull/669),
  [`9cdd8b7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9cdd8b795de2d0b1f61fd1f4d8b14adfe7060c33))

- **a2ats**: Override trim() to rewind _next_position and byte counters (#614)
  ([#670](https://github.com/rajveer43/VeloxQuant-MLX/pull/670),
  [`7fe6856`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7fe68566ee2e3c23c5b17e1d51697aa658d5fc58))

- **cache**: Adapt to mlx_lm 0.32's state/from_state contract change
  ([`77d975e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/77d975e7eef51bdd908989bc8bdd90f92e7fcea9))

- **cache**: Preserve input dtype instead of hardcoding fp16 storage (#622)
  ([#682](https://github.com/rajveer43/VeloxQuant-MLX/pull/682),
  [`57eccab`](https://github.com/rajveer43/VeloxQuant-MLX/commit/57eccab532cc21b9fd972022e4795fd88a6fed54))

- **cache**: Reject unwired observers/bit_width_outlier in KVCacheFactory.create (#633)
  ([#677](https://github.com/rajveer43/VeloxQuant-MLX/pull/677),
  [`5e0a382`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5e0a382fc2c2d3758d63b1534ce940acd539bb3a))

- **gear**: Swap quantize_base axis branches — keys get per-channel quant (#615)
  ([#672](https://github.com/rajveer43/VeloxQuant-MLX/pull/672),
  [`4d1996e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4d1996e191f720a918a282e11e6235751c41d7ef))

- **metal**: Guard D>256 and fix GQA head mapping in fused RVQ attend (#619)
  ([#678](https://github.com/rajveer43/VeloxQuant-MLX/pull/678),
  [`3ccb9bb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3ccb9bb2f6567adadb7186d95f3f4b86739edc49))

- **planning**: Stop crediting phantom memory savings in the estimator (#620)
  ([#680](https://github.com/rajveer43/VeloxQuant-MLX/pull/680),
  [`b9b3765`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b9b376538206b6581c83df1454d8e4880ba2a4ec))

- **quantizers**: Reject codebook sizes that overflow uint8 indices (#621)
  ([#681](https://github.com/rajveer43/VeloxQuant-MLX/pull/681),
  [`a76862a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a76862af7eb60bddcf569bdeb19292479a875241))

- **spectral**: Rescale per-block RMS to codebook std instead of abs-max (#617)
  ([#674](https://github.com/rajveer43/VeloxQuant-MLX/pull/674),
  [`fe12cf4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fe12cf471cf0e92379c2528bd51b337b4b39555b))

- **transfer**: Look up CrossModelMapper layers by target_layer id (#642)
  ([#676](https://github.com/rajveer43/VeloxQuant-MLX/pull/676),
  [`b653020`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b653020bb50240f222e0c51cf77b16aaf79085f5))

- **transfer**: Map selected source-layer positions back to layer ids (#618)
  ([#675](https://github.com/rajveer43/VeloxQuant-MLX/pull/675),
  [`13a622b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/13a622b2479badc350510c69d759f61951182947))

- **vecinfer**: Handle memory-bound attention masks (#612)
  ([#668](https://github.com/rajveer43/VeloxQuant-MLX/pull/668),
  [`b23c5b2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b23c5b27fa039202acea2b731e3ac52f2e70cb51))

- **vecinfer**: Repeat smooth factors per KV group for GQA queries (#616)
  ([#673](https://github.com/rajveer43/VeloxQuant-MLX/pull/673),
  [`9cb7b3a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9cb7b3ac31add5afce9cc596eddf8b9bdaf16dd1))

### Code Style

- Format system prompt server changes ([#671](https://github.com/rajveer43/VeloxQuant-MLX/pull/671),
  [`ec73c70`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ec73c7055cb223fba78f93db699c7c8dd047b922))

- Restore ruff baseline after rebase ([#671](https://github.com/rajveer43/VeloxQuant-MLX/pull/671),
  [`ec73c70`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ec73c7055cb223fba78f93db699c7c8dd047b922))

### Features

- Support native system prompts in servers
  ([#671](https://github.com/rajveer43/VeloxQuant-MLX/pull/671),
  [`ec73c70`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ec73c7055cb223fba78f93db699c7c8dd047b922))

### Testing

- **cache**: Cover post-eviction RoPE positions for issue 611
  ([#666](https://github.com/rajveer43/VeloxQuant-MLX/pull/666),
  [`272b4cf`](https://github.com/rajveer43/VeloxQuant-MLX/commit/272b4cf2d7508399ace781ab8ff26eb136c6cac8))


## v0.91.24 (2026-09-30)

### Bug Fixes

- **cache**: Defer prefill eviction in eight caches (#610)
  ([#665](https://github.com/rajveer43/VeloxQuant-MLX/pull/665),
  [`c059d6e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c059d6e8f22a6a8cad08b33d09263cef8fa900ec))


## v0.91.23 (2026-09-30)

### Bug Fixes

- **eviction**: Stop re-rotating H2O/CurDKV survivors on eviction (#609)
  ([#664](https://github.com/rajveer43/VeloxQuant-MLX/pull/664),
  [`5692da4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5692da4ca4f3571c3c0dc75bd0f11b951ecf6715))

### Chores

- **deps**: Bump urllib3 from 2.7.0 to 2.8.0
  ([#663](https://github.com/rajveer43/VeloxQuant-MLX/pull/663),
  [`eb1a661`](https://github.com/rajveer43/VeloxQuant-MLX/commit/eb1a661ee0d8003738da7461ddf61efee7fc7db0))


## v0.91.22 (2026-09-30)

### Bug Fixes

- **rotation**: Drop m=20/28 from Hadamard gate to prevent silent data corruption
  ([#608](https://github.com/rajveer43/VeloxQuant-MLX/pull/608),
  [`6d86764`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6d867642c5036846750f50e88e322c4d90a7fdfe))

### Chores

- **deps**: Bump brace-expansion from 1.1.18 to 1.1.21 in /docs-site
  ([#594](https://github.com/rajveer43/VeloxQuant-MLX/pull/594),
  [`9ed6a47`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9ed6a47e69de9c74cdce8b1b6b5532d2d170042c))

- **deps**: Bump fast-uri from 3.1.7 to 3.1.8 in /docs-site
  ([#593](https://github.com/rajveer43/VeloxQuant-MLX/pull/593),
  [`f59ff98`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f59ff9846ec94e31ae9293d41c8763307130d385))

- **deps**: Bump joi from 17.13.6 to 17.13.8 in /docs-site
  ([#607](https://github.com/rajveer43/VeloxQuant-MLX/pull/607),
  [`2a3c23f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2a3c23f25c6471d915a05f49ed67996d0cd53553))

- **deps-dev**: Bump undici from 7.29.0 to 7.30.0 in /docs-site
  ([#595](https://github.com/rajveer43/VeloxQuant-MLX/pull/595),
  [`5835525`](https://github.com/rajveer43/VeloxQuant-MLX/commit/58355254237ca6347dcef879ff03e91d7aaaf66e))

### Documentation

- Correct the fused decode-attend speedup claims against a production baseline
  ([#606](https://github.com/rajveer43/VeloxQuant-MLX/pull/606),
  [`668c0f7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/668c0f712e162818e5515e61b1c62ab226d9a91e))


## v0.91.21 (2026-09-30)

### Bug Fixes

- **cache**: Defer SnapKV eviction for later prefill chunks so the mask matches
  ([#605](https://github.com/rajveer43/VeloxQuant-MLX/pull/605),
  [`f5dbe0a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f5dbe0a7a75193c82a20d09a0b8d7192d9cdadd5))

- **metal**: Shrink scalar_predecoded_attend's merge buffer so autotuned nsg fits
  ([#603](https://github.com/rajveer43/VeloxQuant-MLX/pull/603),
  [`6bcc718`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6bcc718375f547e2d7219981fa9586879aceb78b))

### Documentation

- **roofline**: Resolve scalar-quantize headroom question at larger N
  ([#604](https://github.com/rajveer43/VeloxQuant-MLX/pull/604),
  [`ff3fb23`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ff3fb23d47e6b3f178520711facc776057b00408))


## v0.91.20 (2026-09-30)

### Bug Fixes

- **ci**: Pin ruff to 0.16.7 across CI, pre-commit, and pyproject; reformat repo
  ([#599](https://github.com/rajveer43/VeloxQuant-MLX/pull/599),
  [`4f955c4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4f955c4ab4077642ccebeeed289ce282beb460e5))

- **scripts**: Drop tomllib from sync_release_badges.py, breaking 3.10 collection
  ([#602](https://github.com/rajveer43/VeloxQuant-MLX/pull/602),
  [`40a79c7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/40a79c7f288d666fa5374ded28cb3557877f36d6))

- **tests**: Move CLI/recommender drift test out of the no-MLX tree
  ([#601](https://github.com/rajveer43/VeloxQuant-MLX/pull/601),
  [`efdbe92`](https://github.com/rajveer43/VeloxQuant-MLX/commit/efdbe92b0961caae5253652198aa3adbc6ab8c93))


## v0.91.19 (2026-09-30)

### Bug Fixes

- **cache**: Skip GEAR's low-rank correction when it can't pay for itself at decode
  ([#591](https://github.com/rajveer43/VeloxQuant-MLX/pull/591),
  [`e6bf0c8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e6bf0c8aa0c7e90991640f0d716fadda54a83fbd))

### Documentation

- Add Sphinx API reference for Read the Docs
  ([#589](https://github.com/rajveer43/VeloxQuant-MLX/pull/589),
  [`bef4612`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bef461276071667268277f08a53f5d97531cd470))

- Drop comment on the docs optional-dependency group
  ([#589](https://github.com/rajveer43/VeloxQuant-MLX/pull/589),
  [`bef4612`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bef461276071667268277f08a53f5d97531cd470))

- Link the Read the Docs API reference from README
  ([`afedf3d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/afedf3dd18f2d0594413f880b5f02e305bcded2d))

- Simplify wording of pyproject.toml comments
  ([#589](https://github.com/rajveer43/VeloxQuant-MLX/pull/589),
  [`bef4612`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bef461276071667268277f08a53f5d97531cd470))

### Performance Improvements

- **cache**: Skip GEAR's SVD dispatch when the low-rank correction can't be profitable
  ([#591](https://github.com/rajveer43/VeloxQuant-MLX/pull/591),
  [`e6bf0c8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e6bf0c8aa0c7e90991640f0d716fadda54a83fbd))


## v0.91.18 (2026-09-29)

### Performance Improvements

- **cache**: Batch AnchorKV's per-head prefill compression across B*H (#567)
  ([#585](https://github.com/rajveer43/VeloxQuant-MLX/pull/585),
  [`60eb5d4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/60eb5d4eb658083d4cae0358062d498f731c1f77))

- **cache**: Batch ChunkKV's per-head eviction/reuse dispatch across B*H
  ([#582](https://github.com/rajveer43/VeloxQuant-MLX/pull/582),
  [`d157899`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d157899f9a47e482924dbc5a7c3774ebcb352a5a))

- **cache**: Batch CurDKV's per-head leverage-score eviction dispatch across B*H
  ([#584](https://github.com/rajveer43/VeloxQuant-MLX/pull/584),
  [`72912d5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/72912d5e9d80bdba13efd04e1cc4039956194a3b))

- **cache**: Batch CurDKV's per-head leverage-score eviction dispatch across B*H (#565)
  ([#583](https://github.com/rajveer43/VeloxQuant-MLX/pull/583),
  [`051f743`](https://github.com/rajveer43/VeloxQuant-MLX/commit/051f743f838e1e7d1f5efe61c857ad816dfcbee8))

- **cache**: Batch GEAR's Pass 3 low-rank add + sparse-outlier scatter across B*H (#570)
  ([#588](https://github.com/rajveer43/VeloxQuant-MLX/pull/588),
  [`4454421`](https://github.com/rajveer43/VeloxQuant-MLX/commit/445442199452a63f449a7fa6d6b0958590f81798))

- **cache**: Batch MiniCache's per-head SLERP merge/reconstruct across B*H
  ([#584](https://github.com/rajveer43/VeloxQuant-MLX/pull/584),
  [`72912d5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/72912d5e9d80bdba13efd04e1cc4039956194a3b))

- **cache**: Batch NestedKV's per-head prefill scoring + decode append across B*H (#568)
  ([#586](https://github.com/rajveer43/VeloxQuant-MLX/pull/586),
  [`e7fdd30`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e7fdd30add4e09e49cf3e171bea025d25ed5065c))

- **cache**: Batch SVDq's and KVTC's per-head SVD basis fit across heads (#569)
  ([#587](https://github.com/rajveer43/VeloxQuant-MLX/pull/587),
  [`07bad25`](https://github.com/rajveer43/VeloxQuant-MLX/commit/07bad25177686876a0f094eb3dcdd5291a6b455b))


## v0.91.17 (2026-09-29)

### Performance Improvements

- **cache**: Batch CaM's per-head eviction/merge dispatch across B*H
  ([#581](https://github.com/rajveer43/VeloxQuant-MLX/pull/581),
  [`7f8a251`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7f8a251fb882bc7629e1e3ee08b3575c5ed23475))


## v0.91.16 (2026-09-29)

### Performance Improvements

- **cache**: Batch MorphKV's per-head dispatch + recent-window loop across B*H
  ([#578](https://github.com/rajveer43/VeloxQuant-MLX/pull/578),
  [`56477f8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/56477f810eac5e90c3e250b309db1d77d60e6ae8))

- **cache**: Batch PALU's per-head group projection/reconstruction across heads
  ([#579](https://github.com/rajveer43/VeloxQuant-MLX/pull/579),
  [`6bfb4ad`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6bfb4ada80a4753fda3a3dc0a8c03f7aef96e7f1))

- **cache**: Batch SVDq's per-head project/quantize/reconstruct across heads
  ([#580](https://github.com/rajveer43/VeloxQuant-MLX/pull/580),
  [`c973e68`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c973e68f5b9ac8e8c09f5ef909442599ae94bf3a))


## v0.91.15 (2026-09-28)

### Performance Improvements

- **cache**: Batch AgeTiered's per-group requantization across B*H
  ([#574](https://github.com/rajveer43/VeloxQuant-MLX/pull/574),
  [`91d81eb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/91d81ebc4ccc84bf975b28a48aca8012bd24850f))

- **cache**: Batch Keyformer's per-head eviction dispatch across B*H
  ([#575](https://github.com/rajveer43/VeloxQuant-MLX/pull/575),
  [`0ec3280`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0ec32808184a70bca1838ffdf044c085a3e6e279))

- **cache**: Batch KVzip's per-head eviction dispatch across B*H
  ([#577](https://github.com/rajveer43/VeloxQuant-MLX/pull/577),
  [`4c5dc59`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4c5dc5910573c99e1ebba9e2e05e3fae175484b9))

- **cache**: Batch SqueezeAttention's per-head eviction dispatch across B*H
  ([#576](https://github.com/rajveer43/VeloxQuant-MLX/pull/576),
  [`0d3d5d3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0d3d5d3697b9fb85edd01eadc4d0d2218fd23b76))


## v0.91.14 (2026-09-28)

### Performance Improvements

- **cache**: Batch AMC's per-token saliency, tiering, and compression across B*H
  ([#573](https://github.com/rajveer43/VeloxQuant-MLX/pull/573),
  [`2abd68b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2abd68bf609eb73ef6a5752e7056279091212f30))


## v0.91.13 (2026-09-28)

### Performance Improvements

- **cache**: Batch CacheGen's per-head quant/dequant/entropy accounting across B*H
  ([#571](https://github.com/rajveer43/VeloxQuant-MLX/pull/571),
  [`eeae952`](https://github.com/rajveer43/VeloxQuant-MLX/commit/eeae952ad58a8681d535456b839ee375550e161e))

- **cache**: Batch Kitty's per-head channel ranking + mixed-precision quant across B*H
  ([#572](https://github.com/rajveer43/VeloxQuant-MLX/pull/572),
  [`6691860`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6691860094648e3c0b28beb36e4d7276639ac121))


## v0.91.12 (2026-09-28)

### Performance Improvements

- **cache**: Default SnapKV to batched near-tie-verified attention scoring
  ([#551](https://github.com/rajveer43/VeloxQuant-MLX/pull/551),
  [`be3ca1f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/be3ca1ff3a5886bf427002b5b0badaaedbf6e484))


## v0.91.11 (2026-09-28)

### Bug Fixes

- **netlify**: Stop building preview on every PR regardless of path
  ([#550](https://github.com/rajveer43/VeloxQuant-MLX/pull/550),
  [`ba2acd3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ba2acd34114235827cc81f7c4bed7b189b6e079c))

### Documentation

- Clarify citation is appreciated (not license-required) + authorship policy
  ([#547](https://github.com/rajveer43/VeloxQuant-MLX/pull/547),
  [`480b319`](https://github.com/rajveer43/VeloxQuant-MLX/commit/480b3195afcfc68088d1d3b0eb0f2d3f2228af18))

- Research-friendly citation clarity + contributor authorship policy
  ([#547](https://github.com/rajveer43/VeloxQuant-MLX/pull/547),
  [`480b319`](https://github.com/rajveer43/VeloxQuant-MLX/commit/480b3195afcfc68088d1d3b0eb0f2d3f2228af18))

- Tighten MIT attribution wording per review, align GOVERNANCE/CONTRIBUTORS
  ([#547](https://github.com/rajveer43/VeloxQuant-MLX/pull/547),
  [`480b319`](https://github.com/rajveer43/VeloxQuant-MLX/commit/480b3195afcfc68088d1d3b0eb0f2d3f2228af18))


## v0.91.10 (2026-09-28)

### Documentation

- **pyramidkv**: Add bh=256..1024 benchmark points
  ([#549](https://github.com/rajveer43/VeloxQuant-MLX/pull/549),
  [`55a7462`](https://github.com/rajveer43/VeloxQuant-MLX/commit/55a7462f99209e9fbd1d301bf619f2ab99132b40))

- **pyramidkv**: Expand batched-scoring benchmark to full H sweep
  ([#549](https://github.com/rajveer43/VeloxQuant-MLX/pull/549),
  [`55a7462`](https://github.com/rajveer43/VeloxQuant-MLX/commit/55a7462f99209e9fbd1d301bf619f2ab99132b40))

- **readme**: Add Citation section with BibTeX entry
  ([#539](https://github.com/rajveer43/VeloxQuant-MLX/pull/539),
  [`81ad352`](https://github.com/rajveer43/VeloxQuant-MLX/commit/81ad35256f825d3321770347a3c405606d0428ff))

- **readme**: Fix citation year to 2026
  ([#540](https://github.com/rajveer43/VeloxQuant-MLX/pull/540),
  [`52c0b00`](https://github.com/rajveer43/VeloxQuant-MLX/commit/52c0b00a4b57df3e6cd2e3ea3cc651c415c02dd8))

### Performance Improvements

- **cache**: Batch PyramidKV attention scoring and output stacking across B*H
  ([#549](https://github.com/rajveer43/VeloxQuant-MLX/pull/549),
  [`55a7462`](https://github.com/rajveer43/VeloxQuant-MLX/commit/55a7462f99209e9fbd1d301bf619f2ab99132b40))


## v0.91.9 (2026-09-27)

### Performance Improvements

- **cache**: #7 batch L2NormKVCache update across B*H
  ([#538](https://github.com/rajveer43/VeloxQuant-MLX/pull/538),
  [`cfebd0e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cfebd0e292598035bd3b0e04023cd81bbca9990e))


## v0.91.8 (2026-09-26)

### Performance Improvements

- **cache**: #6 batch RocketKVKVCache decode-step paged-summary updates
  ([#537](https://github.com/rajveer43/VeloxQuant-MLX/pull/537),
  [`b72f073`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b72f0739b41a4cb3d98e4ab23989a4566ae003cd))


## v0.91.7 (2026-09-26)

### Chores

- **deps**: Bump image-size from 2.0.2 to 2.0.4 in /docs-site
  ([#531](https://github.com/rajveer43/VeloxQuant-MLX/pull/531),
  [`96280b7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/96280b7e112f13a975f46625c2a64b17e3fea0be))

### Continuous Integration

- **netlify**: Skip build unless landing/ or docs-site/ changed
  ([#536](https://github.com/rajveer43/VeloxQuant-MLX/pull/536),
  [`c7cd91b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c7cd91b10a2670f818c1c1357bae1bb39122398c))

### Performance Improvements

- **cache**: #5 batch XKVCache project/quantize/reconstruct across B*H
  ([#534](https://github.com/rajveer43/VeloxQuant-MLX/pull/534),
  [`9af25c0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9af25c0e9f6f570cb8a65e1e2b083ebbcfff99ff))


## v0.91.6 (2026-09-25)

### Chores

- Untrack paper/ (keep locally, ignore going forward)
  ([#532](https://github.com/rajveer43/VeloxQuant-MLX/pull/532),
  [`547ea41`](https://github.com/rajveer43/VeloxQuant-MLX/commit/547ea41cf31f7593f1a53cffc240de79ec5bd942))

### Performance Improvements

- **cache**: #1 replace ZipCache saliency_mask .tolist() sync with array scatter
  ([#533](https://github.com/rajveer43/VeloxQuant-MLX/pull/533),
  [`c3cecf5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c3cecf5321676a231826d898e99dc2754527d176))

- **cache**: #2 vectorize ZipCache compress row gather via fancy indexing
  ([#533](https://github.com/rajveer43/VeloxQuant-MLX/pull/533),
  [`c3cecf5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c3cecf5321676a231826d898e99dc2754527d176))

- **cache**: #3 vectorize ZipCache reconstruct scatter via fancy indexing
  ([#533](https://github.com/rajveer43/VeloxQuant-MLX/pull/533),
  [`c3cecf5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c3cecf5321676a231826d898e99dc2754527d176))

- **cache**: #4 batch ZipCache compress/reconstruct across B*H
  ([#533](https://github.com/rajveer43/VeloxQuant-MLX/pull/533),
  [`c3cecf5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c3cecf5321676a231826d898e99dc2754527d176))

- **cache**: Vectorize ZipCache saliency routing and batch B*H compress/reconstruct
  ([#533](https://github.com/rajveer43/VeloxQuant-MLX/pull/533),
  [`c3cecf5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c3cecf5321676a231826d898e99dc2754527d176))


## v0.91.5 (2026-09-24)

### Performance Improvements

- **cache**: Batch RocketKV stage-1 SnapKV eviction across B*H
  ([#528](https://github.com/rajveer43/VeloxQuant-MLX/pull/528),
  [`8669e4c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8669e4ca8302f49fa6c189363e9ed1ee8ba6b35d))

- **cache**: Coalesce NSNQuant chunk flushes into one write per tensor
  ([#530](https://github.com/rajveer43/VeloxQuant-MLX/pull/530),
  [`4ebeb27`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4ebeb2719ae761c6b1fd9e4c2c4d7b05718bd66a))

- **cache**: Run NSNQuant VQ nearest-centroid search as one flat GEMM
  ([#530](https://github.com/rajveer43/VeloxQuant-MLX/pull/530),
  [`4ebeb27`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4ebeb2719ae761c6b1fd9e4c2c4d7b05718bd66a))


## v0.91.4 (2026-09-24)

### Performance Improvements

- **cache**: Batch XQuant anchor/reuse quantization across B*H
  ([#529](https://github.com/rajveer43/VeloxQuant-MLX/pull/529),
  [`86a2ec8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/86a2ec8920c5c6ed6b4faad646849a3af7c69bd8))


## v0.91.3 (2026-09-24)

### Chores

- **landing**: Update Plausible analytics site ID
  ([`ee06b14`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ee06b14f62d10dc9993568aa4ab11eb2c38abb7f))

### Documentation

- Fix README badge/link issues and a broken benchmark CLI example
  ([`325c5eb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/325c5ebc54dc9fb3178ff8318ac49a91b6450c58))

### Performance Improvements

- **cache**: Cut redundant numpy round-trip + dtype casts in CurDKV hot path
  ([#526](https://github.com/rajveer43/VeloxQuant-MLX/pull/526),
  [`bc6548a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bc6548a35ac4b8a82b96d4387b5e51cc4f216d93))

- **cache**: Reuse precomputed base dequant in GEAR's per-head reconstruct
  ([#527](https://github.com/rajveer43/VeloxQuant-MLX/pull/527),
  [`768f17a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/768f17ac0438593254d0a519893faea0966bea29))

- **cache**: Vectorize ChunkKV chunk-score pooling, cut redundant dtype casts
  ([#525](https://github.com/rajveer43/VeloxQuant-MLX/pull/525),
  [`0c459ae`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0c459ae434757c54c9c479b6496200a936f1b40b))


## v0.91.2 (2026-09-22)

### Bug Fixes

- Bound RateEstimator memory growth via optional max_owners cap
  ([#502](https://github.com/rajveer43/VeloxQuant-MLX/pull/502),
  [`37a36e0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/37a36e0aff4456101a4c6bcf5216177eb4b5a6f5))

- Eliminate self-recursive make_cache probe in KVCacheBuilder.for_model
  ([#505](https://github.com/rajveer43/VeloxQuant-MLX/pull/505),
  [`1aa20d6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1aa20d64b2b2265d3f1148a38c97fa3e6b866423))

- Eliminate serve.py cold-start recursive cache rebuild (#506)
  ([#520](https://github.com/rajveer43/VeloxQuant-MLX/pull/520),
  [`4983d8e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4983d8eec43a3ae406313b23bb18c0010afceeaf))

- Untrack .bench_tmp/ scratch output and fix gitignore glob
  ([#499](https://github.com/rajveer43/VeloxQuant-MLX/pull/499),
  [`1d193f9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1d193f96efb3f0387d8da85b6cf0f02ddf33ab28))

### Continuous Integration

- Add scoped ruff D-rule check for CLI/UI/artifact-store docstrings
  ([#490](https://github.com/rajveer43/VeloxQuant-MLX/pull/490),
  [`eafec04`](https://github.com/rajveer43/VeloxQuant-MLX/commit/eafec048c26759f4adfd689f1d6009285823912e))

### Documentation

- Add local demo video to README ([#521](https://github.com/rajveer43/VeloxQuant-MLX/pull/521),
  [`7a96128`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7a96128aa5b901cceedd9b9f8fdae925deea6d24))

- Add terse per-version RELEASE_NOTES.md generated from CHANGELOG.md
  ([#480](https://github.com/rajveer43/VeloxQuant-MLX/pull/480),
  [`3d20574`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3d20574f481cec1871a9437766fedf1fffc26ced))

- Backfill docstrings in cachegen_cache.py, adakv_cache.py, gear_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in coordinator files (chunkkv, xkv, squeeze, minicache, xquant)
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in kivi_cache.py, tova_cache.py, snapkv_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in kvquant_cache.py, a2ats_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in kvtc_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in minicache_cache.py, vecinfer_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in palu_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in registry.py, nsnquant_cache.py, svdq_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in turboquant_rvq_cache.py, xkv_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in xquant_cache.py, rocketkv_cache.py, kitty_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings in zipcache_cache.py, skvq_cache.py
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings on benchmarks/*.py (#483)
  ([#488](https://github.com/rajveer43/VeloxQuant-MLX/pull/488),
  [`47c2607`](https://github.com/rajveer43/VeloxQuant-MLX/commit/47c260719dcad707f3c27575041bbac8a6eaf4cc))

- Backfill docstrings on cache/*.py accounting properties
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill docstrings on cache/*.py accounting properties (#482)
  ([#487](https://github.com/rajveer43/VeloxQuant-MLX/pull/487),
  [`fcc4866`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fcc4866744976665f2f4beb9f094577c7edb5051))

- Backfill NpyArtifactStore docstrings (#481)
  ([#486](https://github.com/rajveer43/VeloxQuant-MLX/pull/486),
  [`008ebd3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/008ebd3b6b4ffc92d4a46cb4c527f14570418c85))

- Backfill remaining docstrings (profiling, memory, codebooks, planning, cli, quantizers, handlers)
  (#484) ([#489](https://github.com/rajveer43/VeloxQuant-MLX/pull/489),
  [`195a057`](https://github.com/rajveer43/VeloxQuant-MLX/commit/195a057df6da5147dd9f6d1fe3ed679c0b42f2fa))

- Label AutoOptimizer/CacheRoutePlanner as preview APIs
  ([#503](https://github.com/rajveer43/VeloxQuant-MLX/pull/503),
  [`22fc0db`](https://github.com/rajveer43/VeloxQuant-MLX/commit/22fc0db6c7f3358bade9b7e1be659dd16bcaae08))

- Replace local demo video with YouTube embed link
  ([`8b463d7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8b463d72544ad2240ae0a7e1cc6025a6cdbba8cd))

- Use a clickable thumbnail for the local demo video
  ([`01cceed`](https://github.com/rajveer43/VeloxQuant-MLX/commit/01cceed167ab9e3ed5aea30a9b00f734b56a5270))

### Performance Improvements

- Batch AdaKV's B×H loop and gate per-step recomputation (#504)
  ([#512](https://github.com/rajveer43/VeloxQuant-MLX/pull/512),
  [`d8ce176`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d8ce17699f3059e278a94d1beeffb78be90d89ac))

- Batch GEAR's SVD and base group-quant across B×H (#504)
  ([#515](https://github.com/rajveer43/VeloxQuant-MLX/pull/515),
  [`8a0e9d1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8a0e9d16a6ea28686f7453192a8e4e00e33bbe93))

- Batch KVQuant's B×H loop and remove per-Lloyd-Max-iteration eval (#504)
  ([#514](https://github.com/rajveer43/VeloxQuant-MLX/pull/514),
  [`b0263c1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b0263c12c6dd4781acd22f53733af9ce637e30ca))

- Correct M4 bandwidth table entry, warm up measure_bandwidth_gbps (#509)
  ([#518](https://github.com/rajveer43/VeloxQuant-MLX/pull/518),
  [`3f25230`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3f25230b081b1fef5dd322cf899ce79f34874883))

- Fix PoolBackedKVCache default growth step + superlinear free_all (#510)
  ([#519](https://github.com/rajveer43/VeloxQuant-MLX/pull/519),
  [`a4bbcac`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a4bbcac33e1a3388d9ce85004d3a9613f9b25f79))

- Memoize TurboQuantRVQ's codebook construction (#508)
  ([#517](https://github.com/rajveer43/VeloxQuant-MLX/pull/517),
  [`8e7b86f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8e7b86fdc58160bee90480ba4d320b9a0e390b25))

- Register ahead-of-time warmer for turboquant_rvq's fused Metal kernel (#507)
  ([#516](https://github.com/rajveer43/VeloxQuant-MLX/pull/516),
  [`f7362b7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f7362b7dfa2264382b0068c3d38019b509972368))

### Testing

- Add end-to-end contract tests for Quantizer/KVCache/ArtifactStore
  ([#501](https://github.com/rajveer43/VeloxQuant-MLX/pull/501),
  [`9a35ac4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9a35ac4f9afb6dd67488426bb3971573d42329a6))

- Add missing Metal skip guard to test_pyramidkv_evict.py
  ([#500](https://github.com/rajveer43/VeloxQuant-MLX/pull/500),
  [`872d811`](https://github.com/rajveer43/VeloxQuant-MLX/commit/872d8110733925c20167a4f8995fcbb276f47cce))


## v0.91.1 (2026-09-21)

### Bug Fixes

- **deps**: Split dev extra to exclude release tooling
  ([#477](https://github.com/rajveer43/VeloxQuant-MLX/pull/477),
  [`d014a41`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d014a412e76ba6fc74f7bba794693250f0126bba))

### Continuous Integration

- **copyright-watch**: Guard against a missing RESEND_API_KEY secret
  ([#479](https://github.com/rajveer43/VeloxQuant-MLX/pull/479),
  [`ce94bc3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ce94bc3edc3795ccb80518d5526cd9177c2633ee))

### Documentation

- Add typing status section to CONTRIBUTING.md
  ([#478](https://github.com/rajveer43/VeloxQuant-MLX/pull/478),
  [`6d01852`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6d018521fec7cdad3f4766ace5d74b47d90953d2))


## v0.91.0 (2026-09-21)

### Bug Fixes

- **test**: Make hardware detection test resilient to paravirtual CI environment
  ([`f02fb38`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f02fb38667c436fc1178c6afd6e2e1ada299ecd1))

- **test**: Make hardware detection test resilient to paravirtual CI environment
  ([#471](https://github.com/rajveer43/VeloxQuant-MLX/pull/471),
  [`657869b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/657869be8e70b497b6b64059027e9117cd9a18cf))

### Code Style

- **lint**: Apply ruff formatting to documentation docstrings
  ([`68a3c7b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/68a3c7b2f40acb8f8de7baf01005021b238fac0c))

### Documentation

- Add comprehensive docstring documentation for automatic strategy selection
  ([#471](https://github.com/rajveer43/VeloxQuant-MLX/pull/471),
  [`657869b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/657869be8e70b497b6b64059027e9117cd9a18cf))

- Add comprehensive docstring documentation for automatic strategy selection
  ([#470](https://github.com/rajveer43/VeloxQuant-MLX/pull/470),
  [`17187c4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/17187c4cee75c6c71ce81c47ca1797374a80fd20))

- **readme**: Add total PyPI downloads badge
  ([`b7f6921`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7f6921a5031d746be268b80ad301fbfab51ef6a))

### Features

- **planning**: Implement automatic KV cache strategy selection (RFC #469)
  ([#471](https://github.com/rajveer43/VeloxQuant-MLX/pull/471),
  [`657869b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/657869be8e70b497b6b64059027e9117cd9a18cf))

- **planning**: Implement automatic KV cache strategy selection (RFC #469)
  ([#470](https://github.com/rajveer43/VeloxQuant-MLX/pull/470),
  [`17187c4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/17187c4cee75c6c71ce81c47ca1797374a80fd20))


## v0.90.8 (2026-09-20)

### Bug Fixes

- **cache**: Don't drop window_size bound at N==1 in eviction mask
  ([#463](https://github.com/rajveer43/VeloxQuant-MLX/pull/463),
  [`a60d5db`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a60d5db7f247141f70953c40825711b9b64a8298))

### Performance Improvements

- **a2ats**: Skip redundant codebook float32 re-cast in decode hot path
  ([#464](https://github.com/rajveer43/VeloxQuant-MLX/pull/464),
  [`ea1e30c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ea1e30cf3b78a4c405c128090f365da9bfb416eb))

- **adakv**: Skip redundant mx.eval() in per-token norm accumulator update
  ([#465](https://github.com/rajveer43/VeloxQuant-MLX/pull/465),
  [`71d7308`](https://github.com/rajveer43/VeloxQuant-MLX/commit/71d7308b8dabcc7b798e144a4565b44ad95dc601))

- **age-tiered**: Stop recomputing tier assignment twice per decode step
  ([#466](https://github.com/rajveer43/VeloxQuant-MLX/pull/466),
  [`f4c95c1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f4c95c1a7d983d8435f1153a49bf128f69e06cd0))

- **amc**: Hoist per-tier (rank, bits) config lookup out of the per-token loop
  ([#467](https://github.com/rajveer43/VeloxQuant-MLX/pull/467),
  [`b99c047`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b99c047a5205def38bc860d7a5da4e593568c9d2))

- **anchorkv**: Build ResidualCodec once instead of once per head at prefill
  ([#468](https://github.com/rajveer43/VeloxQuant-MLX/pull/468),
  [`aad12ca`](https://github.com/rajveer43/VeloxQuant-MLX/commit/aad12ca04c8333a9bbcb28239d76b4888d3ae177))


## v0.90.7 (2026-09-20)

### Performance Improvements

- **block-pool**: Maintain fragmentation count incrementally instead of O(n_blocks) rescan
  ([#462](https://github.com/rajveer43/VeloxQuant-MLX/pull/462),
  [`1967110`](https://github.com/rajveer43/VeloxQuant-MLX/commit/19671109ac5bf16d39d6d30409f1bcff38a14334))

- **quantizers**: Cache RoPE inv_freq in CommVQ instead of rebuilding per decode
  ([#461](https://github.com/rajveer43/VeloxQuant-MLX/pull/461),
  [`253dd9a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/253dd9a0305d0153d63e583465f9f53704cf9864))


## v0.90.6 (2026-09-20)

### Performance Improvements

- **quantized-linear**: Cache dequantized weight instead of rebuilding every forward call
  ([#460](https://github.com/rajveer43/VeloxQuant-MLX/pull/460),
  [`ef0290a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ef0290a38fa0baba07af63885fdbb728296a8990))


## v0.90.5 (2026-09-20)

### Performance Improvements

- **spectral-quant**: Keep encode/decode/estimate_inner_product on-device
  ([#459](https://github.com/rajveer43/VeloxQuant-MLX/pull/459),
  [`e5362f8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e5362f827140cf0441ff095a3ef1d310a4ab853a))


## v0.90.4 (2026-09-20)

### Performance Improvements

- **scalar-attend**: Cache tiny param buffers, clarify qjl_encode dot loop
  ([#457](https://github.com/rajveer43/VeloxQuant-MLX/pull/457),
  [`52846df`](https://github.com/rajveer43/VeloxQuant-MLX/commit/52846df09c4daaf918a674780c6719762b4c524b))

- **scalar-attend**: Extend nsg autotune to batched + predecoded kernels
  ([#458](https://github.com/rajveer43/VeloxQuant-MLX/pull/458),
  [`0333dcd`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0333dcd466fef6dbbad1770eb1f94365f438ed01))


## v0.90.3 (2026-09-20)

### Performance Improvements

- **codebooks**: Use mx.searchsorted in ScalarCodebook.quantize, drop per-call import
  ([#455](https://github.com/rajveer43/VeloxQuant-MLX/pull/455),
  [`6617459`](https://github.com/rajveer43/VeloxQuant-MLX/commit/66174596c4d99afd66a4b77811217bf13f83e22a))

- **dsa**: Vectorize 1/2-bit pack/unpack loops, drop heap copy in top_k
  ([#456](https://github.com/rajveer43/VeloxQuant-MLX/pull/456),
  [`6474187`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6474187b5deedf09ca18cce9f0aaaa787b82f807))


## v0.90.2 (2026-09-20)

### Performance Improvements

- **allocators**: Vectorize DP inner loop and k-means distance; fix quadratic concat
  ([#454](https://github.com/rajveer43/VeloxQuant-MLX/pull/454),
  [`37b9313`](https://github.com/rajveer43/VeloxQuant-MLX/commit/37b9313d95f76b18f9c8f8178de091e5435c6dfd))

- **artifacts**: Move mlx imports to module level, fix temp file collisions
  ([`fd37947`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fd37947863a03794ee7d17b8c4b67cb47d1ad9b0))

- **outlier**: Replace per-token heap top-k with vectorized argpartition
  ([#451](https://github.com/rajveer43/VeloxQuant-MLX/pull/451),
  [`bb74404`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bb744040ecee24179ca12dc897d93f984908391d))

- **preconditioners**: Float32 accumulation and cache S in QJL/Hadamard
  ([#453](https://github.com/rajveer43/VeloxQuant-MLX/pull/453),
  [`532c15d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/532c15d4f5103f71b0f96baaccfd37d3386f2a76))

- **routing**: Drop RateEstimator's dead per-request history tracking
  ([#450](https://github.com/rajveer43/VeloxQuant-MLX/pull/450),
  [`6370412`](https://github.com/rajveer43/VeloxQuant-MLX/commit/637041242b44d405c81db12d34dbc9b6b81cc7b3))

- **transfer**: Batch per-head ridge solves in cross-model KV mapper fit
  ([#452](https://github.com/rajveer43/VeloxQuant-MLX/pull/452),
  [`dca047d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/dca047d7c2c968b55de1edfd04f792602ea97de3))

- **ui**: Avoid full-buffer copies on the panel's 1s poll loop
  ([#449](https://github.com/rajveer43/VeloxQuant-MLX/pull/449),
  [`e545a62`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e545a629a714b57ab9bf90ec949f9984c9916e2c))


## v0.90.1 (2026-09-20)

### Performance Improvements

- **profiling**: Remove per-token memory reads and batch mx.eval in KV cache profilers
  ([#448](https://github.com/rajveer43/VeloxQuant-MLX/pull/448),
  [`3832201`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3832201ed94f04afa7f58cf3d39be12748811ef7))


## v0.90.0 (2026-09-19)

### Continuous Integration

- Gate coverage on the MLX lane's 3.12 leg only
  ([#447](https://github.com/rajveer43/VeloxQuant-MLX/pull/447),
  [`203c51d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/203c51d5881b1b4e129ad50b309d9fb5e50d650e))

### Documentation

- Document the coverage gate in CI_AND_TESTING.md
  ([#447](https://github.com/rajveer43/VeloxQuant-MLX/pull/447),
  [`203c51d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/203c51d5881b1b4e129ad50b309d9fb5e50d650e))

### Features

- **testing**: Add pytest-cov with a measured 80% floor
  ([#447](https://github.com/rajveer43/VeloxQuant-MLX/pull/447),
  [`203c51d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/203c51d5881b1b4e129ad50b309d9fb5e50d650e))

- **testing**: Add pytest-cov with a measured 80% floor (#437)
  ([#447](https://github.com/rajveer43/VeloxQuant-MLX/pull/447),
  [`203c51d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/203c51d5881b1b4e129ad50b309d9fb5e50d650e))


## v0.89.0 (2026-09-18)

### Bug Fixes

- **benchmark_scripts**: Hoist gemma4's mid-file imports instead of ignoring E402
  ([#435](https://github.com/rajveer43/VeloxQuant-MLX/pull/435),
  [`7fc9775`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7fc9775f960c5aca40a29ff836fba8f6f7b212ee))

- **cache**: Add strict=True to svdq's per-head zip()
  ([#446](https://github.com/rajveer43/VeloxQuant-MLX/pull/446),
  [`be7501c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/be7501c5d7cbe4203eebc451bfee79836641edf5))

- **cache**: Drop unused nestedkv_score import
  ([#446](https://github.com/rajveer43/VeloxQuant-MLX/pull/446),
  [`be7501c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/be7501c5d7cbe4203eebc451bfee79836641edf5))

- **packaging**: Exclude tests from the wheel, keep them in the sdist (#434)
  ([#440](https://github.com/rajveer43/VeloxQuant-MLX/pull/440),
  [`791908c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/791908ca7aa972a24ae9d057ce2f5cf93da6971d))

### Chores

- Lower Python floor to 3.10, matching mlx's own requirement
  ([#432](https://github.com/rajveer43/VeloxQuant-MLX/pull/432),
  [`26ec112`](https://github.com/rajveer43/VeloxQuant-MLX/commit/26ec11213f0b237b9a412ff3094680fd3f540847))

- **deps**: Bump anyio from 4.13.0 to 4.14.2
  ([#442](https://github.com/rajveer43/VeloxQuant-MLX/pull/442),
  [`a2a0e86`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a2a0e86c93bed5d896e9dcc1ddcdd19abaaaf524))

- **deps**: Bump anyio from 4.13.0 to 4.14.2 in /scripts
  ([#441](https://github.com/rajveer43/VeloxQuant-MLX/pull/441),
  [`6358205`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6358205f71be08c5a7a7cde63c1f8845d5e76192))

### Continuous Integration

- Make ruff check blocking for the shipped package
  ([#446](https://github.com/rajveer43/VeloxQuant-MLX/pull/446),
  [`be7501c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/be7501c5d7cbe4203eebc451bfee79836641edf5))

- Make ruff check blocking for the shipped package (#436)
  ([#446](https://github.com/rajveer43/VeloxQuant-MLX/pull/446),
  [`be7501c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/be7501c5d7cbe4203eebc451bfee79836641edf5))

### Documentation

- Correct stale 3.11 Python-floor references left by #432
  ([#443](https://github.com/rajveer43/VeloxQuant-MLX/pull/443),
  [`1ff0ac7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1ff0ac71e8cebfffd3ed5ceddbff40bfc05c6cd3))

- Correct stale 3.11 Python-floor references left by #432 (#439)
  ([#443](https://github.com/rajveer43/VeloxQuant-MLX/pull/443),
  [`1ff0ac7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1ff0ac71e8cebfffd3ed5ceddbff40bfc05c6cd3))

- **cache**: Backfill docstrings on CLI entry point, panel UI, and artifact store (#424)
  ([#431](https://github.com/rajveer43/VeloxQuant-MLX/pull/431),
  [`480a553`](https://github.com/rajveer43/VeloxQuant-MLX/commit/480a553eeaee98f165fe727cb460c5e331679656))

### Features

- **typing**: Add a per-module mypy strictness ladder
  ([#444](https://github.com/rajveer43/VeloxQuant-MLX/pull/444),
  [`586e097`](https://github.com/rajveer43/VeloxQuant-MLX/commit/586e0979073bac2336b75b89ed5afea4f2d510c2))

- **typing**: Add a per-module mypy strictness ladder (#438)
  ([#444](https://github.com/rajveer43/VeloxQuant-MLX/pull/444),
  [`586e097`](https://github.com/rajveer43/VeloxQuant-MLX/commit/586e0979073bac2336b75b89ed5afea4f2d510c2))

### Refactoring

- **quantizers**: Dedupe eviction-quantizer scaffolding into shared helper
  ([#433](https://github.com/rajveer43/VeloxQuant-MLX/pull/433),
  [`8dbee45`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8dbee45fc92842d601db5239ca49e9401832cb55))

### Testing

- Pin documented Python floor to requires-python so #439 cannot recur
  ([#443](https://github.com/rajveer43/VeloxQuant-MLX/pull/443),
  [`1ff0ac7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1ff0ac71e8cebfffd3ed5ceddbff40bfc05c6cd3))

- Pin the mypy ladder's two module lists together
  ([#444](https://github.com/rajveer43/VeloxQuant-MLX/pull/444),
  [`586e097`](https://github.com/rajveer43/VeloxQuant-MLX/commit/586e0979073bac2336b75b89ed5afea4f2d510c2))


## v0.88.1 (2026-09-18)

### Bug Fixes

- **cache**: Stop AgeTieredKVCache from re-quantizing settled tokens every step (#397)
  ([#430](https://github.com/rajveer43/VeloxQuant-MLX/pull/430),
  [`ef1baee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ef1baee470f9b0e6d4f9609875b29f90812331eb))


## v0.88.0 (2026-09-18)

### Features

- **bench**: Make prompt_len/nsg CLI-configurable in scalar_attend benchmark
  ([#428](https://github.com/rajveer43/VeloxQuant-MLX/pull/428),
  [`6a4da48`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6a4da4853b8716fa72959e6bbb20d20ee00b1c6a))


## v0.87.0 (2026-09-18)

### Features

- **cache**: Add per-method KVCacheConfig.options dataclasses (#420)
  ([#429](https://github.com/rajveer43/VeloxQuant-MLX/pull/429),
  [`d7a80a7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d7a80a74aa01de1366cc2f783d5a7c606aca068f))


## v0.86.3 (2026-09-18)

### Bug Fixes

- **ci**: Run tests/non_metal/ as a whole, not test_mac_recommender.py by name
  ([#427](https://github.com/rajveer43/VeloxQuant-MLX/pull/427),
  [`9336ea8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9336ea89e7062fa8a3bab9d22c1fd97097dbddd4))

- **lint**: Clear F821/F841 ruff violations; wire ruff-check + mypy into CI
  ([#426](https://github.com/rajveer43/VeloxQuant-MLX/pull/426),
  [`c0e6bbf`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c0e6bbfde86dc0de50153139b30c59f8fb0f0042))

### Refactoring

- **cache**: Extract _resolve_head_dim helper, dedupe 8 copies
  ([#415](https://github.com/rajveer43/VeloxQuant-MLX/pull/415),
  [`92ba841`](https://github.com/rajveer43/VeloxQuant-MLX/commit/92ba8416c51e11795100e99df85e8aa9672ad286))


## v0.86.2 (2026-09-17)

### Bug Fixes

- **metal**: Align rabitq_attend/streaming_prefill kernel names with source stems
  ([#417](https://github.com/rajveer43/VeloxQuant-MLX/pull/417),
  [`6e0b147`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6e0b147f28007f95ce9241cdb207095515742fea))

### Documentation

- **metal**: Move streaming-prefill architecture note into docs/
  ([`4e5b3a1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4e5b3a1c7bbc0e8d1161d64e304410df8f09dffd))

### Refactoring

- **cache**: Dispatch KVCacheFactory.create() via a registry table
  ([#416](https://github.com/rajveer43/VeloxQuant-MLX/pull/416),
  [`7c8bf22`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7c8bf2283ef6b0b4df662b3ad0323269c828ecaa))

- **metal**: Extract shared kernel-source-loading + caching helpers
  ([#418](https://github.com/rajveer43/VeloxQuant-MLX/pull/418),
  [`483c22d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/483c22d06e863a00ea227774c7abd15697034b6b))

- **quantizers**: Route zipcache channel_quant/dequant through shared group-quant helper
  ([#419](https://github.com/rajveer43/VeloxQuant-MLX/pull/419),
  [`6a138c4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6a138c4e8aa4665e83762f6ec1472cce412d4b4d))


## v0.86.1 (2026-09-17)

### Bug Fixes

- **cache**: Raise QuantizerConfigError instead of bare ValueError for config validation
  ([#410](https://github.com/rajveer43/VeloxQuant-MLX/pull/410),
  [`1f8a345`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1f8a3454d72f02ab759b73930a7c16df91bcd6df))

- **core**: Re-export BlockPoolExhaustedError and OwnerAlreadyActiveError
  ([#414](https://github.com/rajveer43/VeloxQuant-MLX/pull/414),
  [`2a12e87`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2a12e87c1ea3c49972c234bb614f4d09f9e1a8be))

- **metal**: Key crosskv_rope's kernel cache on the real dtype, not a collapsed label
  ([#411](https://github.com/rajveer43/VeloxQuant-MLX/pull/411),
  [`0f56817`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0f568173f3c3becdf15111684d09ec2e70c1625c))

- **metal**: Round comm_vq grid to threadgroup multiple; remove invalid template_names kwarg
  ([#412](https://github.com/rajveer43/VeloxQuant-MLX/pull/412),
  [`cc302d4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cc302d434da0f4bfec2cf72a8688267fa171d46b))

- **quantizers**: Replace CompositeQuantizer's NumPy round-trip with on-device MLX scatter
  ([#413](https://github.com/rajveer43/VeloxQuant-MLX/pull/413),
  [`d4aa911`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d4aa911e2429f193ab077f81ff0e1c6d55c2f26c))

### Refactoring

- **cache**: Extract shared reader-counting helper for xquant/minicache
  ([#409](https://github.com/rajveer43/VeloxQuant-MLX/pull/409),
  [`18e0aa9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/18e0aa9a3614307c41c634a2b2727d921078fb8e))


## v0.86.0 (2026-09-17)

### Documentation

- **blog**: Honest KIVI Metal kernel benchmark on Qwen3-8B
  ([`715a1ab`](https://github.com/rajveer43/VeloxQuant-MLX/commit/715a1ab3ff5200046a47118e9356262f6e26a8f0))

- **blog**: Honest QFilters benchmark on Qwen3-8B
  ([`d319478`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d319478ffa6da4b583726777edc76f67ba017cc4))

- **blog**: Honest TurboQuantRVQ benchmark on Qwen3-8B
  ([`bded781`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bded7818f26a33f1bca98f5064a41166fdf8f11d))

- **blog**: Honest VecInfer benchmark on Qwen3-8B
  ([`f585dd1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f585dd14168d601a703866a529a150f85913c94a))

- **blog**: QFilters budget sweep finds a coherence cliff on Qwen3-8B
  ([`5296152`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5296152b02bd2472fe29bc42f219482fd2d2720f))

- **blog**: QFilters real-calibration follow-up on Qwen3-8B
  ([`6d879a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6d879a65edc3304f0d65d80f1d53abc88c1414b5))

### Features

- **cache**: Warn/raise on low QFilters retention before output degrades
  ([`0463b55`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0463b554bff80933c888f8c7b3c7bf9d40913576))


## v0.85.0 (2026-09-17)

### Features

- Declare and test Python 3.13/3.14 support
  ([`a909628`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a909628f449bf69c3020685c2df68335ce86d96b))


## v0.84.1 (2026-09-17)

### Bug Fixes

- **ci**: Honor GitHub's actual rate-limit cooldown in copyright-watch
  ([`7815ff5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7815ff5c8b9c56fb585cac2e754de96505299062))


## v0.84.0 (2026-09-17)

### Bug Fixes

- **ci**: Copyright-watch false positives and silent query failures
  ([`41cfc1b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/41cfc1b19504af5176596f0da69c32dd776ce15c))

### Continuous Integration

- Add throwaway macos runner Metal availability probe (issue #395)
  ([`698e569`](https://github.com/rajveer43/VeloxQuant-MLX/commit/698e5699fa4f6e749b15cff99c7173f6c1105ece))

- Formalize metal pytest marker + run MLX suite on every PR (issue #395)
  ([#396](https://github.com/rajveer43/VeloxQuant-MLX/pull/396),
  [`e992835`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e992835d9d5a85d90bb83b3f708153bffa1af0a2))

### Features

- **ci**: Auto-generate copyright-watch queries from all 43 cache methods
  ([`ab81875`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ab81875302052b823f34743a33c949ab07ba2677))


## v0.83.23 (2026-09-16)

### Bug Fixes

- **cache**: Eviction caches no longer corrupt prefill/decode attention via mask="causal" (issue
  #370) ([#392](https://github.com/rajveer43/VeloxQuant-MLX/pull/392),
  [`454821b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/454821bed03edc8c51f37092b1497e8e33009cf3))

- **cache**: Skvq trim() silently corrupts flush-frontier state (issue #26)
  ([#369](https://github.com/rajveer43/VeloxQuant-MLX/pull/369),
  [`a498f7c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a498f7c6811e2e10b8d88b8e0b19b336708db651))

- **cli**: Sync recommend argparse choices with mac_recommender.py (issue #391)
  ([`7d3b4c4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7d3b4c468ad8de8c6a9c4d62c928db386726f17d))

### Code Style

- **cache**: Ruff-format snapkv mask fix from #392
  ([#393](https://github.com/rajveer43/VeloxQuant-MLX/pull/393),
  [`f7747af`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f7747af19989ea9dc4ea68e3b55348c5ca6c168b))


## v0.83.22 (2026-09-16)

### Bug Fixes

- **cache**: SlidingWindowKVCache now actually evicts (issue #274)
  ([#388](https://github.com/rajveer43/VeloxQuant-MLX/pull/388),
  [`b6ad648`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b6ad6481e1b96ad5d68c65ab2b7924180ce97a55))


## v0.83.21 (2026-09-16)

### Bug Fixes

- **cache**: Raise xquant_residual_bits default from 0 to 4 (issue #380)
  ([#386](https://github.com/rajveer43/VeloxQuant-MLX/pull/386),
  [`69d533c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/69d533c80beb1af6e3055b94d3e01c4c0b74518d))

### Chores

- Drop duplicate author entry and stale GitPython pin comment
  ([#387](https://github.com/rajveer43/VeloxQuant-MLX/pull/387),
  [`3f2fb89`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3f2fb89bd51ac2514652c8203c807437aedfd187))


## v0.83.20 (2026-09-15)

### Bug Fixes

- **cache**: Guard A2ATSKVCache.merge() against silent batching substitution
  ([#385](https://github.com/rajveer43/VeloxQuant-MLX/pull/385),
  [`d842ee7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d842ee73857ad6cd895aa7f36c2000aa177a6c99))


## v0.83.19 (2026-09-15)

### Bug Fixes

- **cache**: Guard skvq against silent merge() substitution (issue #26)
  ([#384](https://github.com/rajveer43/VeloxQuant-MLX/pull/384),
  [`3ab502d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3ab502d862bb992ca76700bddaaee83102ed05dc))

### Documentation

- **cache**: Warn about xquant_residual_bits=0's unsafe default in field help (issue #35)
  ([#384](https://github.com/rajveer43/VeloxQuant-MLX/pull/384),
  [`3ab502d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3ab502d862bb992ca76700bddaaee83102ed05dc))


## v0.83.18 (2026-09-15)

### Bug Fixes

- **cache**: Guard skvq against silent merge() substitution (issue #26)
  ([#383](https://github.com/rajveer43/VeloxQuant-MLX/pull/383),
  [`bec339c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bec339c3a83284c57d80e8f7d812caf09c9ea26d))


## v0.83.17 (2026-09-15)

### Bug Fixes

- **cache**: Zipcache merge() guard silently substituted plain fp16 cache (issue #36)
  ([#382](https://github.com/rajveer43/VeloxQuant-MLX/pull/382),
  [`c391311`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c39131193eb825898c0261fa3a82a98e56dddf20))


## v0.83.16 (2026-09-15)

### Bug Fixes

- **cache**: Xquant merge() guard silently severed cross-layer basis sharing (issue #35)
  ([#381](https://github.com/rajveer43/VeloxQuant-MLX/pull/381),
  [`6d89b25`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6d89b2522bc4ea206b70d4f20877d7e6e95c583d))


## v0.83.15 (2026-09-15)

### Bug Fixes

- **cache**: Turboquant_rvq merge() guard silently disabled compression on every request (issue #32)
  ([#376](https://github.com/rajveer43/VeloxQuant-MLX/pull/376),
  [`c63f006`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c63f0063bf6e013776710744a2c3e8e004110094))

- **cache**: Vecinfer merge() guard silently disabled VQ compression (issue #33)
  ([#377](https://github.com/rajveer43/VeloxQuant-MLX/pull/377),
  [`714fa20`](https://github.com/rajveer43/VeloxQuant-MLX/commit/714fa204c0b4d9a89b4ed027de5bb3f39d84f73b))

- **cache**: Xkv merge() guard silently severed cross-layer basis sharing (issue #34)
  ([#379](https://github.com/rajveer43/VeloxQuant-MLX/pull/379),
  [`7c2700e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7c2700e37f804a3497d4d0a7dd81470d3e571567))


## v0.83.14 (2026-09-15)

### Bug Fixes

- **cache**: Tova merge() batching guard (issue #31)
  ([#375](https://github.com/rajveer43/VeloxQuant-MLX/pull/375),
  [`4e4148d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4e4148dcf0364fa762b53e8a1c0953410421fdeb))


## v0.83.13 (2026-09-15)

### Bug Fixes

- **cache**: Svdq per-head SVD basis, merge() guard, --set array parsing (issue #30)
  ([#374](https://github.com/rajveer43/VeloxQuant-MLX/pull/374),
  [`c3daaa9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c3daaa9bd4b65637f84696dff552676a262fd067))


## v0.83.12 (2026-09-15)

### Bug Fixes

- **cache**: Streaming_llm merge() batching guard and tokens_kept telemetry gap (issue #29)
  ([#373](https://github.com/rajveer43/VeloxQuant-MLX/pull/373),
  [`2e7d02e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2e7d02ea84100d3e746f4c0f311551b35e2dc02c))


## v0.83.11 (2026-09-15)

### Bug Fixes

- **cache**: Squeeze silent merge() substitution + squeeze_resolved_budget field leak (issue #28)
  ([#372](https://github.com/rajveer43/VeloxQuant-MLX/pull/372),
  [`db2eaed`](https://github.com/rajveer43/VeloxQuant-MLX/commit/db2eaed05d5cc797e903a12c2077eec6f9e15aa8))


## v0.83.10 (2026-09-15)

### Bug Fixes

- **cache**: Snapkv silent merge() substitution + trim() corruption (issue #27)
  ([#371](https://github.com/rajveer43/VeloxQuant-MLX/pull/371),
  [`3de9e2c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3de9e2cd01b2e9406d9273cb72b6b6becbc0070f))


## v0.83.9 (2026-09-14)

### Bug Fixes

- **cache**: Guard palu against silent merge() substitution; fix field_schema (issue #23)
  ([#368](https://github.com/rajveer43/VeloxQuant-MLX/pull/368),
  [`8871807`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8871807fe8cc835881d334567ea83dbe4d12ef44))

- **cache**: Guard palu against silent merge() substitution; fix field_schema (issue #23)
  ([#367](https://github.com/rajveer43/VeloxQuant-MLX/pull/367),
  [`d457ec1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d457ec1d9136da597260646709007cad4e617eba))

- **cache**: Guard pyramidkv against silent merge() substitution; curate field_schema (issue #24)
  ([#368](https://github.com/rajveer43/VeloxQuant-MLX/pull/368),
  [`8871807`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8871807fe8cc835881d334567ea83dbe4d12ef44))

- **cache**: Guard pyramidkv against silent merge() substitution; curate field_schema (issue #24)
  ([#367](https://github.com/rajveer43/VeloxQuant-MLX/pull/367),
  [`d457ec1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d457ec1d9136da597260646709007cad4e617eba))

- **cache**: Guard qfilters against silent merge() substitution (issue #25)
  ([#368](https://github.com/rajveer43/VeloxQuant-MLX/pull/368),
  [`8871807`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8871807fe8cc835881d334567ea83dbe4d12ef44))

- **cache**: Pyramidkv silent merge() substitution + field_schema leak (issue #24)
  ([#367](https://github.com/rajveer43/VeloxQuant-MLX/pull/367),
  [`d457ec1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d457ec1d9136da597260646709007cad4e617eba))

- **cache**: Qfilters silent merge() substitution (issue #25)
  ([#368](https://github.com/rajveer43/VeloxQuant-MLX/pull/368),
  [`8871807`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8871807fe8cc835881d334567ea83dbe4d12ef44))


## v0.83.8 (2026-09-14)

### Bug Fixes

- **cache**: Guard palu against silent merge() substitution; fix field_schema (issue #23)
  ([#366](https://github.com/rajveer43/VeloxQuant-MLX/pull/366),
  [`41d9870`](https://github.com/rajveer43/VeloxQuant-MLX/commit/41d987085f9f3b46caf681564833198a2534795b))

- **cache**: Nestedkv's zero-padded ragged heads corrupt attention; also fix batching (issue #21)
  ([#364](https://github.com/rajveer43/VeloxQuant-MLX/pull/364),
  [`73ac248`](https://github.com/rajveer43/VeloxQuant-MLX/commit/73ac248a70e29524a2503e90292399c5f4f5b853))

- **cache**: NSNQuantKVCache is silently unbatchable-unsafe (issue #22)
  ([#365](https://github.com/rajveer43/VeloxQuant-MLX/pull/365),
  [`6d0acb5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6d0acb5f8a44c5c6c9bb5cd8f6d7f306d3a930e6))


## v0.83.7 (2026-09-14)

### Bug Fixes

- **cache**: Kvtc is invisible to /v1/kv/stats and loses compression under batched serving (issue
  #17) ([#360](https://github.com/rajveer43/VeloxQuant-MLX/pull/360),
  [`b83a005`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b83a005f6d3b8ca6f61c0391f9ca6a5c2ed7375a))

- **cache**: Kvzip loses all eviction under batched serving (issue #18)
  ([#361](https://github.com/rajveer43/VeloxQuant-MLX/pull/361),
  [`f7318b8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f7318b8a007ef23c22f64988a3b996769df2502f))

- **cache**: Minicache loses cross-layer merging under batched serving (issue #19)
  ([#362](https://github.com/rajveer43/VeloxQuant-MLX/pull/362),
  [`2c12c3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2c12c3f2613633cd5914ec6e375e4a999ebd0b45))

- **cache**: Morphkv loses all eviction under batched serving (issue #20)
  ([#363](https://github.com/rajveer43/VeloxQuant-MLX/pull/363),
  [`ff3d281`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ff3d281906573bd69f9ab241d7a80d0fe470212e))


## v0.83.6 (2026-09-14)

### Bug Fixes

- **cache**: Kvquant loses n_sink config and its quantization under batched serving
  ([#359](https://github.com/rajveer43/VeloxQuant-MLX/pull/359),
  [`88bee7f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/88bee7fb7570e2303285da0e84fd69da1167ad86))


## v0.83.5 (2026-09-14)

### Bug Fixes

- **cache**: Stop knorm from silently losing eviction under batched serving
  ([#357](https://github.com/rajveer43/VeloxQuant-MLX/pull/357),
  [`8dbc1f6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8dbc1f64a5257cc9c5deed3bb05cb6f4fd0f9ce5))


## v0.83.4 (2026-09-14)

### Bug Fixes

- **registry**: Add missing n_sink_tokens to kivi_sink's config fields
  ([#356](https://github.com/rajveer43/VeloxQuant-MLX/pull/356),
  [`c1ab722`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c1ab722bbe296fb2dc22d6d7496c608a616fe499))


## v0.83.3 (2026-09-13)

### Bug Fixes

- **registry**: Expose real config fields for methods missing from _CONFIG_FIELDS
  ([#355](https://github.com/rajveer43/VeloxQuant-MLX/pull/355),
  [`d8c4674`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d8c4674c65af379193323264ab52e2eb539f65b4))


## v0.83.2 (2026-09-13)

### Bug Fixes

- **landing**: Scope playground footer-hide rule to the playground page only
  ([`a58ab9c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a58ab9c7e903ed9e684a16af42fc358ad96e7e2d))

- **readme**: Use real Loom thumbnail URL from oEmbed
  ([`c564143`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c564143cf5eb6617026bf35c127210700728ee72))

- **registry**: Update stale adakv paper-deviation caveat
  ([#354](https://github.com/rajveer43/VeloxQuant-MLX/pull/354),
  [`97be391`](https://github.com/rajveer43/VeloxQuant-MLX/commit/97be391fd8ade9646147f8694d05d09dfbb0f050))

### Build System

- **deps**: Move requirements.txt out of repo root
  ([`0762c9b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0762c9b40d48c3084faae6974b47bdeba8612f6f))

### Documentation

- Note PEP 561 py.typed support in intro overview
  ([`8c9d500`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8c9d5009706e21a78ee74b7361541c077f306e0e))

- Sync getting-started pages and changelog with current source
  ([`19da461`](https://github.com/rajveer43/VeloxQuant-MLX/commit/19da46143ce33c9ca2dd556b662d424152893cfd))

- **algorithms**: Fix leftover KVCacheBuilder.build() call in spectral.md
  ([`f83ade9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f83ade984b7db4cc44c02dee9e67dce49ad008c5))

- **algorithms**: Fix standalone-method examples and stale API calls
  ([`54a6b76`](https://github.com/rajveer43/VeloxQuant-MLX/commit/54a6b7639604b91a2db5aa8a62ccd74b5ef1db1f))

- **api**: Fix exceptions-api.md and memory-api.md against source
  ([`8fd8e9d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8fd8e9d4ea1a42f121c96e94f1548343817ed763))

- **api**: Rewrite fabricated allocators/cache/core/spectral/metal API pages
  ([`96d737c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/96d737ce4794dc259fe073ba6ee706629e18dea8))

- **control-panel**: Correct Optional-field count from 25 to 20
  ([`778698a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/778698a2f84d771892b53d812bdc49a74657cbcc))

- **control-panel**: Document --set overrides and optional-field blanking
  ([`2fd1f00`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2fd1f00ead02af8c6422250aeafd3174a0ac943d))

- **metal-kernels**: Add missing PyramidKV and TOVA fused-evict kernels
  ([`5c13e1b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5c13e1b23e7a31710a9a24c341fa36fd028e8ddd))

- **mlx-lm-integration**: Fix nonexistent bits/value_bits fields and API calls
  ([`6b861ad`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6b861adb4608e4b1e92ee30e0ba292972a860e40))

- **readme**: Add demo video thumbnail linking to Loom recording
  ([`feacd40`](https://github.com/rajveer43/VeloxQuant-MLX/commit/feacd408bfc5c6b9f6e63f2d8cac72dcd36f6039))

- **readme**: Add Star History chart
  ([`5deb06a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5deb06ad6a277463c12d8e150440abdeccc70c5c))


## v0.83.1 (2026-09-12)

### Bug Fixes

- **landing**: Use kivi 2-bit in quickstart example, not turboquant_rvq 1-bit
  ([`ab97d36`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ab97d365ddf0c7f58e2f2e794bf27012e2b4eb97))

### Build System

- **deps**: Bump urllib3 from 2.6.3 to 2.7.0
  ([#352](https://github.com/rajveer43/VeloxQuant-MLX/pull/352),
  [`caa457a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/caa457acbf1f7ac9a905bc0b484f0e77f532178f))


## v0.83.0 (2026-09-12)

### Bug Fixes

- Resolve remaining ruff violations flagged under current select
  ([`11b478a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/11b478a4ce9ad97af5885d4f3d422fe0d5961f5a))

- **allocators**: Narrow Optional next/prev choice in ratequant rebalance
  ([`009219a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/009219a960dc02cf2161119dfa79ad7717bc8810))

- **cache**: Fix chunkkv/composite/sliding-window type errors
  ([`fff9bea`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fff9beaf9923d6593eed6546806cf051af5bedb1))

- **cache**: Recognize PEP 604 `X | None` as Optional in describe_field
  ([`6768d4a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6768d4af26bf4e8e195449bab49d331f0900ae9b))

- **cache**: Type KVCacheFactory.create()'s dual cache hierarchy
  ([`932701e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/932701eab764e92d657abf4be98a5b07b998153b))

- **dsa**: Make MaxHeap generic over its value type
  ([`06fbf9d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/06fbf9d9f79f3214eaa90ff521b2876867fbc587))

- **metal**: Reword comment mypy misparses as a type comment
  ([`6144e07`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6144e07b65e1815f09df1b9c7e49daa7f51a3947))

- **quantizers**: Fix rabitq.py encode() override and dead-code errors
  ([`1925b50`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1925b5083f5b1cc774592d5848e236c367758b9e))

- **quantizers**: Type CodebookFactory/PreconditionerFactory call sites
  ([`eb328f3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/eb328f39f42fa8b540cb0a7f96a5193dd687fffb))

- **spectral**: Type CodebookFactory.create() calls and EncodedVector guards
  ([`b1050d3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b1050d3a1645f2394d341a50db3c8cb25a8102de))

- **tools**: Annotate mac_recommender's knobs dict as dict[str, Any]
  ([`d66b986`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d66b98642bae492c807de7a718ede09c586eca3e))

### Build System

- **deps**: Bump aiohttp from 3.14.1 to 3.14.3
  ([#351](https://github.com/rajveer43/VeloxQuant-MLX/pull/351),
  [`66d6a11`](https://github.com/rajveer43/VeloxQuant-MLX/commit/66d6a1110b7b6255f931ffaa330f2f134ab3bed0))

- **deps**: Bump pillow from 12.2.0 to 12.3.0
  ([#350](https://github.com/rajveer43/VeloxQuant-MLX/pull/350),
  [`7a96dab`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7a96dabe1619e1d3ef8834852a25562bc1575131))

### Chores

- **deps**: Replace requirements.local.txt with a full venv freeze
  ([`714df1a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/714df1adc27bd631ade00a70c47068f4a294c5ba))

### Code Style

- Apply ruff format and autofix repo-wide baseline
  ([`42b46db`](https://github.com/rajveer43/VeloxQuant-MLX/commit/42b46db69343ff00227d54b11f3a6e18d69c1d36))

- Enable ruff C4 (flake8-comprehensions) and fix its 66 violations
  ([`e04ffe6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e04ffe6067da78bcbed32d4b117ba2af62505e3d))

- Enable ruff PTH (flake8-use-pathlib) and fix its 13 violations
  ([`a8bb166`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a8bb166cd6fb26b9bc7b994010ab1105276a9f82))

- Enable ruff RET (flake8-return) and fix its 14 violations
  ([`01f26e4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/01f26e4d3767ebfb2ec4e35e10c98432cd9b67e9))

- Enable ruff SIM (flake8-simplify) and fix its 27 violations
  ([`13abf4a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/13abf4a2941d455a54d10306b3780f85091f85d8))

- Standardize `from __future__ import annotations` across the package
  ([`70f5b2e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/70f5b2ecd05f53aa1c2076327a2ff1c94187352b))

### Documentation

- Add module docstrings for artifacts/cache/codebooks/core (PEP 257)
  ([`ef03013`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ef03013134edfd2eedab7cab09fb49127e7ece72))

- Add module docstrings for core/dsa/handlers (PEP 257)
  ([`f4a69b2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f4a69b21fe9cd2b636aeb15c19cebbe1db7d48a0))

- Add module docstrings for math/memory/observers/outlier/preconditioners (PEP 257)
  ([`eb681e9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/eb681e9f2bc932f563461088ffcdf82ba97490cd))

- Add module docstrings for quantizers/spectral/transforms/weight (PEP 257)
  ([`2b35733`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2b357335050c5b6692f139c0bc1df5562f9a1de7))

- **lint**: Record the rejected-rule-group and E501 audit trail
  ([`9d8e65c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9d8e65c4680b8fe620ef5c2c48c4327358771502))

### Features

- **packaging**: Add PEP 561 py.typed marker
  ([`427b958`](https://github.com/rajveer43/VeloxQuant-MLX/commit/427b958761458fc8e7e602cfcb0f2f42e6867995))


## v0.82.2 (2026-09-12)

### Bug Fixes

- **cache**: Wire VecInfer fused_sdpa to actually reduce live memory
  ([`a7908d5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a7908d5714cbd0c55c3234790ae16ff42f48d6dc))


## v0.82.1 (2026-09-11)

### Bug Fixes

- **cache**: Warn instead of silently swallowing make_cache() failures
  ([#349](https://github.com/rajveer43/VeloxQuant-MLX/pull/349),
  [`6208d6f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6208d6fdd18292c995259066256f38699b216f78))


## v0.82.0 (2026-09-11)

### Bug Fixes

- **cli**: Add missing Dict import in serve.py type hints
  ([`b5581fe`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b5581fe2b224763402dfc573b8c2d68b6a74f3c8))

- **cli**: Warn when --set targets a field irrelevant to the chosen method
  ([#348](https://github.com/rajveer43/VeloxQuant-MLX/pull/348),
  [`e52bc0c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e52bc0c74c935b08934a0e3853d580c083d50cd8))

- **landing**: Correct algorithm count from 33 to 43
  ([`2e65441`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2e6544184ccf81384198864c10500e973ee314ce))

- **landing**: Improve light-mode text contrast in several sections
  ([`c300a63`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c300a638aa8ddbb80ae17848b65ccf4330629f0b))

- **playground**: Fix Compression Lab light theme leaking dark surfaces
  ([`445b385`](https://github.com/rajveer43/VeloxQuant-MLX/commit/445b3853ca8f76d8bbd684ad612e8a176612e0ba))

- **playground**: Fix light theme leaking dark surfaces on recommendation card
  ([`45cce17`](https://github.com/rajveer43/VeloxQuant-MLX/commit/45cce171c94fff792da2b1f46b8b6934b26ffb8f))

- **playground**: Fix Metal Benchmarks loading errors and light theme
  ([`f44a549`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f44a549fd7b7b15eecfa854ae007578a726a540d))

- **playground**: Fix remaining light-mode contrast issues
  ([`a086797`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a0867979d7a1fd12a2072d53608286124912b5d4))

### Chores

- **landing**: Bump cache-busting query strings for styles.css/playground.js
  ([`4f9d44e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4f9d44e66533ce8a35060b5eca6dfc329f47cce6))

### Documentation

- **readme**: Replace Netlify domain with veloxquant.dev
  ([`a3cc578`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a3cc5781fbe60b97ec962dd8ace5e9456be8b199))

### Features

- **playground**: Add M5 to Apple Silicon chip selector
  ([`fa6a77f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fa6a77f461fe8c9937911ccc3d620a7ee73a7cbc))

### Performance Improvements

- **h2o**: Vectorize per-eviction row drop instead of Python index list
  ([#347](https://github.com/rajveer43/VeloxQuant-MLX/pull/347),
  [`6cdf282`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6cdf282178dd9ab1a870fb9742f8a3629db3f05d))


## v0.81.2 (2026-09-10)

### Bug Fixes

- **snapkv**: Store storage dtype as name to fix deepcopy crash
  ([`0f1c9ad`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0f1c9ada549396874d66d0880aab0b5db662cad6))

### Documentation

- Add Node.js SDK developer blog
  ([`10c40fb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/10c40fb1e0c94588c22f44b5baeed30f59949893))

- **blog**: Polish Node.js SDK blog title and copy
  ([`cfa9c49`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cfa9c49198d5e263feb9a20e684c4199d80411e8))


## v0.81.1 (2026-09-09)

### Bug Fixes

- **landing**: Remove internal repo paths from visitor-facing copy
  ([#340](https://github.com/rajveer43/VeloxQuant-MLX/pull/340),
  [`0a13417`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0a13417db9c90f27d661904c5146570672116ee7))

### Build System

- **deps**: Bump @swc/html from 1.15.40 to 1.16.2 in /docs-site
  ([#335](https://github.com/rajveer43/VeloxQuant-MLX/pull/335),
  [`0e1cf35`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0e1cf35fd1f5de49341a88a3b6e45d8aaf05363f))

- **deps**: Bump colord from 2.9.3 to 2.10.0 in /docs-site
  ([#339](https://github.com/rajveer43/VeloxQuant-MLX/pull/339),
  [`ab1e696`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ab1e6963d424e6bbc306343a3e014d3383108493))

- **deps**: Bump js-yaml from 3.15.1 to 3.15.2 in /docs-site
  ([#338](https://github.com/rajveer43/VeloxQuant-MLX/pull/338),
  [`d1cbc59`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d1cbc593718f85835e12454f9dc866a424de437f))

- **deps**: Bump svgo from 3.3.4 to 3.3.5 in /docs-site
  ([#337](https://github.com/rajveer43/VeloxQuant-MLX/pull/337),
  [`988081f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/988081feaaa0430e5d3e6bcc1dfcc407b0e24f45))

### Documentation

- Link npm package for Node.js users
  ([`5f6fd60`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5f6fd60bb3912a5e7455ee903012f79a1cac7ea6))

- Make architecture guide reader friendly
  ([`780314a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/780314a24fd770add8dfbc2c3ae1617b20fecda9))


## v0.81.0 (2026-09-09)

### Documentation

- Add end-to-end architecture guide ([#336](https://github.com/rajveer43/VeloxQuant-MLX/pull/336),
  [`fac5e7e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fac5e7e57c17ff0024cc7e84c2932b0b99ef6a4d))

- Fix architecture preview links ([#336](https://github.com/rajveer43/VeloxQuant-MLX/pull/336),
  [`fac5e7e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fac5e7e57c17ff0024cc7e84c2932b0b99ef6a4d))

- Link architecture guide in sidebar ([#336](https://github.com/rajveer43/VeloxQuant-MLX/pull/336),
  [`fac5e7e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fac5e7e57c17ff0024cc7e84c2932b0b99ef6a4d))

### Features

- Add MLX Metal worker protocol ([#336](https://github.com/rajveer43/VeloxQuant-MLX/pull/336),
  [`fac5e7e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fac5e7e57c17ff0024cc7e84c2932b0b99ef6a4d))

- Add veloxquant_mlx/cli/worker.py ([#336](https://github.com/rajveer43/VeloxQuant-MLX/pull/336),
  [`fac5e7e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fac5e7e57c17ff0024cc7e84c2932b0b99ef6a4d))

- Add veloxquant_mlx/tests/metal/test_worker_kernel_parity.py
  ([#336](https://github.com/rajveer43/VeloxQuant-MLX/pull/336),
  [`fac5e7e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fac5e7e57c17ff0024cc7e84c2932b0b99ef6a4d))

- Expose worker command ([#336](https://github.com/rajveer43/VeloxQuant-MLX/pull/336),
  [`fac5e7e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fac5e7e57c17ff0024cc7e84c2932b0b99ef6a4d))


## v0.80.1 (2026-09-08)

### Chores

- Remove cache bookkeeping audit report from repo
  ([#334](https://github.com/rajveer43/VeloxQuant-MLX/pull/334),
  [`3c15238`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3c15238d9db8525f6832cfda4c4f6e082741752d))

### Code Style

- Fix ruff format on kv_kernel_gqa_packing_recheck.py
  ([#332](https://github.com/rajveer43/VeloxQuant-MLX/pull/332),
  [`3d2661d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3d2661d054bdb1bfd20184810076e939b7b2fea4))

### Documentation

- **kernels**: Correct stale GQA head-packing finding, add eviction/quant benchmarks
  ([#332](https://github.com/rajveer43/VeloxQuant-MLX/pull/332),
  [`3d2661d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3d2661d054bdb1bfd20184810076e939b7b2fea4))

- **kernels**: Correct stale GQA head-packing finding, add eviction/quant benchmarks to landing
  ([#332](https://github.com/rajveer43/VeloxQuant-MLX/pull/332),
  [`3d2661d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3d2661d054bdb1bfd20184810076e939b7b2fea4))

### Performance Improvements

- **cache**: Add fused Metal kernels for TOVA eviction
  ([#333](https://github.com/rajveer43/VeloxQuant-MLX/pull/333),
  [`279a0ec`](https://github.com/rajveer43/VeloxQuant-MLX/commit/279a0ec9886613c2ef10c3260a7b3b2e9d861b68))

- **cache**: Batch H2O eviction across heads, fix TOVA offset test, correct KIVI memory docs
  ([#334](https://github.com/rajveer43/VeloxQuant-MLX/pull/334),
  [`3c15238`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3c15238d9db8525f6832cfda4c4f6e082741752d))

- **cache**: Deferred-lineage and virtual-V routes for TOVA multi-token eviction
  ([#333](https://github.com/rajveer43/VeloxQuant-MLX/pull/333),
  [`279a0ec`](https://github.com/rajveer43/VeloxQuant-MLX/commit/279a0ec9886613c2ef10c3260a7b3b2e9d861b68))


## v0.80.0 (2026-09-08)

### Features

- **landing**: Add VeloxQuant Studio waitlist modal
  ([#330](https://github.com/rajveer43/VeloxQuant-MLX/pull/330),
  [`6cab917`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6cab917a456dbe9e1a494c01acfae824580abbfd))

- **panel**: Add Hugging Face Hub search to model picker
  ([#331](https://github.com/rajveer43/VeloxQuant-MLX/pull/331),
  [`387de25`](https://github.com/rajveer43/VeloxQuant-MLX/commit/387de25c0dd5cd6980de4cba3e511a74333e1012))


## v0.79.1 (2026-09-08)

### Bug Fixes

- **panel**: Surface method-discovery failures and validate serve options
  ([#329](https://github.com/rajveer43/VeloxQuant-MLX/pull/329),
  [`98b544e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/98b544e89d69c4aedba99608c616e5d9146093bf))


## v0.79.0 (2026-09-07)

### Bug Fixes

- **landing**: Bump styles.css cache-busting version for social-link styles
  ([#328](https://github.com/rajveer43/VeloxQuant-MLX/pull/328),
  [`756446d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/756446dc0f56e168aa665938b1f3c827782c7899))

### Features

- **landing**: Add X, LinkedIn, and Discord social links to footer
  ([#328](https://github.com/rajveer43/VeloxQuant-MLX/pull/328),
  [`756446d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/756446dc0f56e168aa665938b1f3c827782c7899))


## v0.78.0 (2026-09-07)

### Bug Fixes

- **landing**: Bump asset cache-busting versions for the model search release
  ([#324](https://github.com/rajveer43/VeloxQuant-MLX/pull/324),
  [`94b2e5c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/94b2e5ccbd344ed87f91ba6b21a96afec1b3f0bd))

### Chores

- **landing**: Add intent-search keywords and WebSite schema, additive only
  ([#326](https://github.com/rajveer43/VeloxQuant-MLX/pull/326),
  [`73c7461`](https://github.com/rajveer43/VeloxQuant-MLX/commit/73c746196dfb7a2d93094fb0c775ec496f4338c5))

- **seo**: Add PyPI keywords/classifiers and docs-site page metadata, additive only
  ([#327](https://github.com/rajveer43/VeloxQuant-MLX/pull/327),
  [`d60f532`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d60f532eea5fad4669ebc26df1e84919b8ef32f9))

### Code Style

- Apply ruff format to base.py and test_scalar_attend.py
  ([#321](https://github.com/rajveer43/VeloxQuant-MLX/pull/321),
  [`2ae0f95`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2ae0f9551f87f0980c23ddfb54db8f8cea6b8190))

### Documentation

- **readme**: Add Ecosystem section linking the sibling SDKs
  ([#320](https://github.com/rajveer43/VeloxQuant-MLX/pull/320),
  [`e27408c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e27408c151d20a63aa27a3d049c2ab69c5df5b52))

- **readme**: Drop VeloxQuant Studio from the Ecosystem section
  ([#320](https://github.com/rajveer43/VeloxQuant-MLX/pull/320),
  [`e27408c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e27408c151d20a63aa27a3d049c2ab69c5df5b52))

- **readme**: Simplify — 557 -> 364 lines
  ([#320](https://github.com/rajveer43/VeloxQuant-MLX/pull/320),
  [`e27408c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e27408c151d20a63aa27a3d049c2ab69c5df5b52))

- **readme**: Surface the website with a badge and a named link row
  ([#320](https://github.com/rajveer43/VeloxQuant-MLX/pull/320),
  [`e27408c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e27408c151d20a63aa27a3d049c2ab69c5df5b52))

### Features

- **landing**: Add Product Hunt badge to the hero
  ([#322](https://github.com/rajveer43/VeloxQuant-MLX/pull/322),
  [`8e23343`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8e23343fe525d8c36ba9327d4cbe5a729cc2b39b))

- **landing**: Add Swift SDK ecosystem card, fix nav CSS scoping
  ([#322](https://github.com/rajveer43/VeloxQuant-MLX/pull/322),
  [`8e23343`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8e23343fe525d8c36ba9327d4cbe5a729cc2b39b))

- **landing**: Promote Kotlin package to a live JitPack link, redesign ecosystem banner
  ([#326](https://github.com/rajveer43/VeloxQuant-MLX/pull/326),
  [`73c7461`](https://github.com/rajveer43/VeloxQuant-MLX/commit/73c746196dfb7a2d93094fb0c775ec496f4338c5))

- **landing**: Promote Kotlin package to a live JitPack link, redesign ecosystem banner
  ([#325](https://github.com/rajveer43/VeloxQuant-MLX/pull/325),
  [`c73604d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c73604d40dff54c541e5372a8bc9af820a90a37d))

- **landing**: Promote macOS app to a full-width featured banner
  ([#322](https://github.com/rajveer43/VeloxQuant-MLX/pull/322),
  [`8e23343`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8e23343fe525d8c36ba9327d4cbe5a729cc2b39b))

- **playground**: Search real Hugging Face models for the memory calculator
  ([#323](https://github.com/rajveer43/VeloxQuant-MLX/pull/323),
  [`f82f47c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f82f47c7f4e9dd056213632c8832c58842ef0d91))


## v0.77.1 (2026-09-06)

### Bug Fixes

- **cache**: Preserve native cache types on hybrid-attention models
  ([#319](https://github.com/rajveer43/VeloxQuant-MLX/pull/319),
  [`cb1ec3c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cb1ec3c2437c6bec49236b700e7d9e40a2a2b769))

### Documentation

- **readme**: Add visitor counter badge
  ([#319](https://github.com/rajveer43/VeloxQuant-MLX/pull/319),
  [`cb1ec3c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cb1ec3c2437c6bec49236b700e7d9e40a2a2b769))


## v0.77.0 (2026-09-05)

### Bug Fixes

- **landing**: Improve hero text contrast against background
  ([`d814379`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d814379c60853d60b5bd5760ef93426d9bcc35e5))

- **landing**: Unify footer across pages, fix privacy.html SEO gaps, correct method count
  ([#316](https://github.com/rajveer43/VeloxQuant-MLX/pull/316),
  [`78a010c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/78a010c941fd5f49be116297b942e1846ba3ce82))

### Features

- **landing**: Add interactive Studio showcase and kernel roofline benchmarks
  ([`012d99c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/012d99c1208f463d301388927496011558b40ff0))

### Performance Improvements

- **metal**: Autotune nsg in scalar_fused_decode_attend (1.2-4.2x)
  ([#317](https://github.com/rajveer43/VeloxQuant-MLX/pull/317),
  [`3ef8c98`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3ef8c9863462b52d3d1acdc63d3e035eb423b859))

### Refactoring

- **landing**: Refresh hero, nav, and add methods/why-it-matters sections
  ([#316](https://github.com/rajveer43/VeloxQuant-MLX/pull/316),
  [`78a010c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/78a010c941fd5f49be116297b942e1846ba3ce82))

- **landing**: Unify pill nav across all pages, restyle playground/benchmarks
  ([#316](https://github.com/rajveer43/VeloxQuant-MLX/pull/316),
  [`78a010c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/78a010c941fd5f49be116297b942e1846ba3ce82))


## v0.76.0 (2026-09-05)

### Code Style

- Fix lint (E741, B023, UP045, F401) and apply ruff format
  ([#315](https://github.com/rajveer43/VeloxQuant-MLX/pull/315),
  [`afda2ea`](https://github.com/rajveer43/VeloxQuant-MLX/commit/afda2eace5d05809969e014e8afa268d64d54f5a))

### Documentation

- **blog**: Add linked results-focused companion post for cross-layer batching
  ([#315](https://github.com/rajveer43/VeloxQuant-MLX/pull/315),
  [`afda2ea`](https://github.com/rajveer43/VeloxQuant-MLX/commit/afda2eace5d05809969e014e8afa268d64d54f5a))

### Features

- **metal**: Cross-layer batched decode-attend kernel + real-model validation (#307 pt.1)
  ([#315](https://github.com/rajveer43/VeloxQuant-MLX/pull/315),
  [`afda2ea`](https://github.com/rajveer43/VeloxQuant-MLX/commit/afda2eace5d05809969e014e8afa268d64d54f5a))


## v0.75.1 (2026-09-04)

### Performance Improvements

- **landing**: Fix CLS from announcement banner, lazy-load Zendesk, minify at build
  ([#314](https://github.com/rajveer43/VeloxQuant-MLX/pull/314),
  [`d2d3f55`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d2d3f5540bf04720d55ecdb335b79feb6fad59b1))


## v0.75.0 (2026-09-03)

### Code Style

- Apply ruff format ([#312](https://github.com/rajveer43/VeloxQuant-MLX/pull/312),
  [`0671348`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0671348d8c1131ad486a7d617aa6a2e1741cdb47))

### Features

- **cache**: Verify, tune, and extend MLX prefix-cache reuse
  ([#312](https://github.com/rajveer43/VeloxQuant-MLX/pull/312),
  [`0671348`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0671348d8c1131ad486a7d617aa6a2e1741cdb47))


## v0.74.0 (2026-09-03)

### Chores

- **ci**: Stop landing/docs-only pushes from bumping the package version
  ([#304](https://github.com/rajveer43/VeloxQuant-MLX/pull/304),
  [`2d98f3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2d98f3f544f9ecb924f6bce9165f536bfe33c467))

### Documentation

- **kernels**: Explain why no real-model benchmark was run for #307/#308
  ([#309](https://github.com/rajveer43/VeloxQuant-MLX/pull/309),
  [`32a872c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/32a872c6097c1939570641c42a43c9bcd5a6ee9e))

### Features

- **landing**: Add Zendesk web widget for support chat
  ([`4b40325`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4b4032529953edff0891a3cec4df3795f3c5e635))

### Performance Improvements

- **metal**: Add GQA head-packing to scalar_fused_decode_attend
  ([#309](https://github.com/rajveer43/VeloxQuant-MLX/pull/309),
  [`32a872c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/32a872c6097c1939570641c42a43c9bcd5a6ee9e))

- **metal**: GQA head-packing + SIMD-shuffle spike for scalar_fused_decode_attend (#307, #308)
  ([#309](https://github.com/rajveer43/VeloxQuant-MLX/pull/309),
  [`32a872c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/32a872c6097c1939570641c42a43c9bcd5a6ee9e))

- **metal**: Investigate SIMD-shuffle sharing for GQA decode (issue #308)
  ([#309](https://github.com/rajveer43/VeloxQuant-MLX/pull/309),
  [`32a872c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/32a872c6097c1939570641c42a43c9bcd5a6ee9e))


## v0.73.0 (2026-09-03)

### Bug Fixes

- **landing**: Don't name third-party vendors in privacy policy
  ([#303](https://github.com/rajveer43/VeloxQuant-MLX/pull/303),
  [`d9a5788`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d9a578841d037c8640702fa3e603767583136d84))

- **landing**: Unlink privacy.html from site navigation
  ([#303](https://github.com/rajveer43/VeloxQuant-MLX/pull/303),
  [`d9a5788`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d9a578841d037c8640702fa3e603767583136d84))

### Build System

- **deps**: Bump fast-uri from 3.1.5 to 3.1.7 in /docs-site
  ([#302](https://github.com/rajveer43/VeloxQuant-MLX/pull/302),
  [`3b23d1b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3b23d1b2f5bc21854946059190167be0068e05dd))

### Features

- **landing**: Add privacy policy page, update Studio link to v0.1.1
  ([#303](https://github.com/rajveer43/VeloxQuant-MLX/pull/303),
  [`d9a5788`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d9a578841d037c8640702fa3e603767583136d84))

- **landing**: Add privacy policy, update Studio download to v0.1.1
  ([#303](https://github.com/rajveer43/VeloxQuant-MLX/pull/303),
  [`d9a5788`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d9a578841d037c8640702fa3e603767583136d84))


## v0.72.0 (2026-09-02)

### Bug Fixes

- **landing**: Bump styles.css cache-busting version
  ([#301](https://github.com/rajveer43/VeloxQuant-MLX/pull/301),
  [`9789f69`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9789f6979a1664aedf69cb586abd18e4575d9e52))

### Features

- **landing**: Add npm/Go/Rust SDK links to install, footer, and nav
  ([#301](https://github.com/rajveer43/VeloxQuant-MLX/pull/301),
  [`9789f69`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9789f6979a1664aedf69cb586abd18e4575d9e52))

- **landing**: Add SDK keywords to meta/JSON-LD for search visibility
  ([#301](https://github.com/rajveer43/VeloxQuant-MLX/pull/301),
  [`9789f69`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9789f6979a1664aedf69cb586abd18e4575d9e52))


## v0.71.1 (2026-09-02)

### Bug Fixes

- **landing**: Bump styles.css cache-busting version
  ([#300](https://github.com/rajveer43/VeloxQuant-MLX/pull/300),
  [`cf027e6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cf027e6c0f8e8d9540d45c385b4e1464ea262513))

- **landing**: Cache-bust main.js/calc.js/playground.js
  ([#299](https://github.com/rajveer43/VeloxQuant-MLX/pull/299),
  [`bb6dbcf`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bb6dbcfbc39765d908926a50234e153c93731411))


## v0.71.0 (2026-09-02)

### Documentation

- Document `veloxquant auto-config` CLI (issue #253, PR #295)
  ([#296](https://github.com/rajveer43/VeloxQuant-MLX/pull/296),
  [`0c6ff17`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0c6ff17c1cd8927a7c7867b8621eb73c0eb2b1a9))

### Features

- **landing**: Add dismissible Studio release announcement banner
  ([#297](https://github.com/rajveer43/VeloxQuant-MLX/pull/297),
  [`59b7ce3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/59b7ce3acdf4f3399fc3991b89105320f9f64f0b))

- **landing**: Replace Studio waitlist with direct download link
  ([#297](https://github.com/rajveer43/VeloxQuant-MLX/pull/297),
  [`59b7ce3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/59b7ce3acdf4f3399fc3991b89105320f9f64f0b))


## v0.70.0 (2026-09-02)

### Code Style

- Fix ruff-format drift on master ([#294](https://github.com/rajveer43/VeloxQuant-MLX/pull/294),
  [`9678bc7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9678bc7a47a45ec29bc0603f4cd109ffc61ff1a4))

### Documentation

- **kernels**: Roofline analysis of KV-cache quantize/dequantize kernels (issue #259)
  ([#293](https://github.com/rajveer43/VeloxQuant-MLX/pull/293),
  [`22cf4d2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/22cf4d2e5799a1a3c4eaa192a728a0058cae3a43))

### Features

- Add `veloxquant auto-config` CLI for select_kv_cache_config()
  ([#295](https://github.com/rajveer43/VeloxQuant-MLX/pull/295),
  [`afd425c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/afd425cf341fcc0c527249890cd08b96b2c9c99b))


## v0.69.1 (2026-09-02)

### Build System

- **deps**: Bump browserslist from 4.28.2 to 4.28.8 in /docs-site
  ([#291](https://github.com/rajveer43/VeloxQuant-MLX/pull/291),
  [`1829678`](https://github.com/rajveer43/VeloxQuant-MLX/commit/182967829ab832727981f25077db3f18400b4537))

- **deps**: Bump postcss-selector-parser in /docs-site
  ([#288](https://github.com/rajveer43/VeloxQuant-MLX/pull/288),
  [`fef0881`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fef088122d6e3c786c21092419bfbef16486946d))

- **deps**: Bump transformers from 5.7.0 to 5.10.1
  ([#290](https://github.com/rajveer43/VeloxQuant-MLX/pull/290),
  [`a5b2a9c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a5b2a9cdfc88ac431b1d9cfd2f9b0bc8d20a9e97))

### Performance Improvements

- **cache**: Investigate zero-copy KV-cache access (issue #255)
  ([#292](https://github.com/rajveer43/VeloxQuant-MLX/pull/292),
  [`6eb204d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6eb204d6143f7121b815cfbdcc36646df0b86b57))


## v0.69.0 (2026-09-01)

### Features

- **cache**: Add AgeTieredKV (issue #256) — investigates position/age-gated multi-tier KV precision
  ([#289](https://github.com/rajveer43/VeloxQuant-MLX/pull/289),
  [`801f7f2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/801f7f255ebe324fc8cced8a0a1a464635f76a00))


## v0.68.0 (2026-09-01)

### Features

- **profiling**: Add MLXCacheProfiler + `veloxquant profile` CLI
  ([#287](https://github.com/rajveer43/VeloxQuant-MLX/pull/287),
  [`11bb5c1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/11bb5c10b4bfda9f30d3d3d0499b6172de784618))


## v0.67.3 (2026-09-01)

### Bug Fixes

- **landing**: Cache-bust styles.css to unstick stale immutable cache
  ([`fb48290`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fb48290125a4a5a1dbabcf100f0e683acdf5afb3))

### Documentation

- Fix stale algorithm counts on intro/overview, add robots.txt
  ([`d090155`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d0901551514cb86037d6fed68314732a43035cf6))


## v0.67.2 (2026-09-01)

### Bug Fixes

- **panel**: Make Copy buttons work reliably in control panel
  ([`ef67598`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ef67598d74be82ee38bc5fbb1855e802dd4550eb))


## v0.67.1 (2026-08-31)

### Bug Fixes

- **docs-site**: Disable Algolia contextualSearch, index has no facets
  ([#285](https://github.com/rajveer43/VeloxQuant-MLX/pull/285),
  [`7238456`](https://github.com/rajveer43/VeloxQuant-MLX/commit/72384569acb56d8eb8b9e7307acadd4528ca9098))

### Code Style

- Apply ruff format to metal-kernels.md code blocks
  ([#284](https://github.com/rajveer43/VeloxQuant-MLX/pull/284),
  [`9e627e7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9e627e71249e6f9811b1cbd77bc92824aadc37ca))

### Documentation

- Add manual Algolia indexing script
  ([`9fb24a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9fb24a62b6d83679e73eac8cdff5a6144f25fa00))

- Document 8 missing Metal kernel modules
  ([#284](https://github.com/rajveer43/VeloxQuant-MLX/pull/284),
  [`9e627e7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9e627e71249e6f9811b1cbd77bc92824aadc37ca))

- Rename Algolia env vars to clearer ALGOLIA_* names
  ([`a95657d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a95657d9b99a58991809c1cb6a14cd6385e7a54d))


## v0.67.0 (2026-08-30)

### Bug Fixes

- Use MDX-safe truncate marker in prefill-roofline blog post
  ([#280](https://github.com/rajveer43/VeloxQuant-MLX/pull/280),
  [`e85cf3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e85cf3f118e3ded0838b802c23461e45075af78d))

### Code Style

- Apply ruff format to CacheRoute files (pre-existing, unrelated to #277)
  ([#280](https://github.com/rajveer43/VeloxQuant-MLX/pull/280),
  [`e85cf3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e85cf3f118e3ded0838b802c23461e45075af78d))

- Fix ruff-format violation in test_flash_prefill.py
  ([#280](https://github.com/rajveer43/VeloxQuant-MLX/pull/280),
  [`e85cf3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e85cf3f118e3ded0838b802c23461e45075af78d))

### Features

- Causal prefill attention + from-scratch flash kernel investigation
  ([#280](https://github.com/rajveer43/VeloxQuant-MLX/pull/280),
  [`e85cf3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e85cf3f118e3ded0838b802c23461e45075af78d))

### Performance Improvements

- Measurement-driven tuning pass on flash_prefill_attend
  ([#280](https://github.com/rajveer43/VeloxQuant-MLX/pull/280),
  [`e85cf3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e85cf3f118e3ded0838b802c23461e45075af78d))


## v0.66.0 (2026-08-30)

### Features

- CacheRoute rate-aware session admission and shard placement (#278)
  ([#279](https://github.com/rajveer43/VeloxQuant-MLX/pull/279),
  [`2258961`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2258961427a8995d44fbcb17094da378f7c93373))


## v0.65.0 (2026-08-28)

### Bug Fixes

- Correct sliding-window test assumption after finding real eviction bug
  ([#275](https://github.com/rajveer43/VeloxQuant-MLX/pull/275),
  [`143a4b6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/143a4b693a528641f93825a869c62d8445939450))

### Features

- Add KV-cache workload replay benchmark
  ([#275](https://github.com/rajveer43/VeloxQuant-MLX/pull/275),
  [`143a4b6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/143a4b693a528641f93825a869c62d8445939450))

- Add KV-cache workload replay benchmark (#258)
  ([#275](https://github.com/rajveer43/VeloxQuant-MLX/pull/275),
  [`143a4b6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/143a4b693a528641f93825a869c62d8445939450))


## v0.64.0 (2026-08-28)

### Bug Fixes

- Satisfy ruff-format on embedded code blocks in auto-config guide
  ([#273](https://github.com/rajveer43/VeloxQuant-MLX/pull/273),
  [`7fefa1c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7fefa1c4d6cc065ae0efd02e257ae5f664e5e9c5))

### Features

- Add hardware-aware automatic KV-cache configuration
  ([#273](https://github.com/rajveer43/VeloxQuant-MLX/pull/273),
  [`7fefa1c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7fefa1c4d6cc065ae0efd02e257ae5f664e5e9c5))

- Hardware-aware automatic KV quantization configuration
  ([#273](https://github.com/rajveer43/VeloxQuant-MLX/pull/273),
  [`7fefa1c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7fefa1c4d6cc065ae0efd02e257ae5f664e5e9c5))


## v0.63.0 (2026-08-28)

### Bug Fixes

- Satisfy ruff-format check on embedded code block
  ([#272](https://github.com/rajveer43/VeloxQuant-MLX/pull/272),
  [`114d023`](https://github.com/rajveer43/VeloxQuant-MLX/commit/114d02306ba243149d1f5f31431cc1a73ce1bb7f))

- Satisfy ruff-format on pre-existing blog post
  ([#272](https://github.com/rajveer43/VeloxQuant-MLX/pull/272),
  [`114d023`](https://github.com/rajveer43/VeloxQuant-MLX/commit/114d02306ba243149d1f5f31431cc1a73ce1bb7f))

### Documentation

- Add blog post documenting the fused RVQ quantize+pack kernel
  ([#270](https://github.com/rajveer43/VeloxQuant-MLX/pull/270),
  [`ead3eb0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ead3eb0f308445e64a862ef2818a94e3ad4729d1))

- Add docs-site pages for KVCacheProfiler
  ([#272](https://github.com/rajveer43/VeloxQuant-MLX/pull/272),
  [`114d023`](https://github.com/rajveer43/VeloxQuant-MLX/commit/114d02306ba243149d1f5f31431cc1a73ce1bb7f))

- Make profiling guide lead with payoff and quickstart
  ([#272](https://github.com/rajveer43/VeloxQuant-MLX/pull/272),
  [`114d023`](https://github.com/rajveer43/VeloxQuant-MLX/commit/114d02306ba243149d1f5f31431cc1a73ce1bb7f))

- Publish KIVI multi-model benchmark results and validation scripts
  ([#271](https://github.com/rajveer43/VeloxQuant-MLX/pull/271),
  [`86a191a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/86a191ad0bc6d530d51c4680f9f6fa0c0a1bee50))

### Features

- Add KV-cache kernel and memory profiler
  ([#272](https://github.com/rajveer43/VeloxQuant-MLX/pull/272),
  [`114d023`](https://github.com/rajveer43/VeloxQuant-MLX/commit/114d02306ba243149d1f5f31431cc1a73ce1bb7f))


## v0.62.2 (2026-08-28)

### Performance Improvements

- Fuse RVQ quantize and bit-pack into a single Metal kernel
  ([#269](https://github.com/rajveer43/VeloxQuant-MLX/pull/269),
  [`cf09711`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cf097113f40b97f9fdce7813aca1c36f3efb2085))


## v0.62.1 (2026-08-28)

### Performance Improvements

- Warm KIVI Metal kernels at cache-build time (#250)
  ([#268](https://github.com/rajveer43/VeloxQuant-MLX/pull/268),
  [`5ac6b9b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5ac6b9ba99b495c7f6fbdf00b0d4e01935c7f81e))


## v0.62.0 (2026-08-27)

### Features

- Harden block pool allocator (exhaustion, concurrency, defrag)
  ([#267](https://github.com/rajveer43/VeloxQuant-MLX/pull/267),
  [`e323dd0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e323dd0d6195d59982249f60244ac1d4c29950ea))


## v0.61.0 (2026-08-27)

### Features

- Add sitemap/robots.txt and fix missing meta tags for SEO
  ([#265](https://github.com/rajveer43/VeloxQuant-MLX/pull/265),
  [`a5914a4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a5914a4c1e9ca44744471a626eb0c20ae2bccdef))


## v0.60.0 (2026-08-27)

### Features

- Drive real mlx_lm.generate() traffic through the block pool allocator
  ([#263](https://github.com/rajveer43/VeloxQuant-MLX/pull/263),
  [`a9c6d86`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a9c6d8699426880279e4df3d1f77b4662faab54e))


## v0.59.0 (2026-08-27)

### Bug Fixes

- Satisfy ruff format on embedded code snippets in memory-api.md
  ([`ed94283`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ed942833b885541ec542bdf7bad25443c0b91e31))

### Continuous Integration

- Email direct alert on copyright-watch hits via Resend
  ([`5c7afd0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5c7afd0456048becae5c4c6e929b4c28f78050e7))

### Documentation

- Add docs-site + changelog entries for the block pool allocator
  ([#261](https://github.com/rajveer43/VeloxQuant-MLX/pull/261),
  [`b318ba2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b318ba21dc0488dc50de7f86839b6a18de2d3320))

### Features

- Add KV-cache-aware block pool allocator
  ([#261](https://github.com/rajveer43/VeloxQuant-MLX/pull/261),
  [`b318ba2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b318ba21dc0488dc50de7f86839b6a18de2d3320))


## v0.58.0 (2026-08-26)

### Bug Fixes

- **ci**: Pin GitPython <3.1.60 to unbreak semantic-release
  ([`02fda25`](https://github.com/rajveer43/VeloxQuant-MLX/commit/02fda25b1df0e72e49247be7b7f933db87bcc59a))

### Code Style

- Fix pre-existing ruff-format drift on master
  ([#247](https://github.com/rajveer43/VeloxQuant-MLX/pull/247),
  [`3f08868`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3f08868297e7aec6d7c9b950dd77c7c3b769dbf5))

- Fix ruff format violations in embedded code fences
  ([#247](https://github.com/rajveer43/VeloxQuant-MLX/pull/247),
  [`3f08868`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3f08868297e7aec6d7c9b950dd77c7c3b769dbf5))

- Fix ruff format/lint failures on weight-reservoir files
  ([#247](https://github.com/rajveer43/VeloxQuant-MLX/pull/247),
  [`3f08868`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3f08868297e7aec6d7c9b950dd77c7c3b769dbf5))

### Documentation

- Fix stale method count in package/citation metadata (41 -> 43)
  ([#248](https://github.com/rajveer43/VeloxQuant-MLX/pull/248),
  [`e96f2ea`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e96f2ea4fdbcf9b9c744c8ce99048d984c4bb79b))

- Fix stale method count in package/citation metadata (41 -> 43)
  ([`78f63d1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/78f63d1052c8539820a9e91563efbf62cae56838))

### Features

- **weight**: Mmap-backed reservoir for pre-quantized model weights
  ([#247](https://github.com/rajveer43/VeloxQuant-MLX/pull/247),
  [`3f08868`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3f08868297e7aec6d7c9b950dd77c7c3b769dbf5))

### Performance Improvements

- **metal**: Skip redundant fp32 cast in turboquant_scalar_quantize for fp16 input
  ([#21](https://github.com/rajveer43/VeloxQuant-MLX/pull/21),
  [`fd6f1ea`](https://github.com/rajveer43/VeloxQuant-MLX/commit/fd6f1ea7e5d6df1497b740ac9eaee3526036a4c4))


## v0.57.1 (2026-08-25)

### Bug Fixes

- **ui**: Harden static-file path containment check in control panel
  ([`c1086a1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c1086a1fbb2ee098f77d81fd970e6d6b9a0b6cac))

### Chores

- **landing**: Add Plausible analytics
  ([#244](https://github.com/rajveer43/VeloxQuant-MLX/pull/244),
  [`cf14196`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cf14196fe3b680f31cc815808f0ce36658935c52))

- **landing**: Add Plausible analytics
  ([#243](https://github.com/rajveer43/VeloxQuant-MLX/pull/243),
  [`9780e3e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9780e3ed83af8640d9c46b2d42c168c0475b6aec))

### Refactoring

- **landing**: Calmer, human-centric hero and dedicated benchmarks page
  ([#245](https://github.com/rajveer43/VeloxQuant-MLX/pull/245),
  [`0d7f044`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0d7f044796185f32ebb2eddc5b48635643ac8880))


## v0.57.0 (2026-08-22)

### Bug Fixes

- **docs-site**: Patch npm vulnerabilities via dependency overrides
  ([`8d83691`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8d836913cc4dacf30d0a00801d57e3c46607c713))

### Documentation

- Remove dangling links to deleted OPTIMIZATION_FINDINGS.md
  ([`36f04fe`](https://github.com/rajveer43/VeloxQuant-MLX/commit/36f04fee7cf7f1917f03d4532105a1dd897d5e03))

- **readme**: Rewrite for human voice, no content changes
  ([`922774e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/922774e28440fadc7a4cb8f10c1c38905ee8aa7d))

### Features

- **landing**: Link to VS Code extension
  ([`6e9164c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6e9164cc5a385bc8cde7dab2ec99a781e4a64f2a))

### Refactoring

- **landing**: Remove Benchmarks section from landing page
  ([#241](https://github.com/rajveer43/VeloxQuant-MLX/pull/241),
  [`9256347`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9256347e55da10be5c81b96999019a15822ae2a7))

- **landing**: Remove Comparison section from landing page
  ([#241](https://github.com/rajveer43/VeloxQuant-MLX/pull/241),
  [`9256347`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9256347e55da10be5c81b96999019a15822ae2a7))

- **landing**: Remove confusing Quality Cost section from landing page
  ([#241](https://github.com/rajveer43/VeloxQuant-MLX/pull/241),
  [`9256347`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9256347e55da10be5c81b96999019a15822ae2a7))

- **landing**: Remove How It Works explainer section from landing page
  ([#241](https://github.com/rajveer43/VeloxQuant-MLX/pull/241),
  [`9256347`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9256347e55da10be5c81b96999019a15822ae2a7))

- **landing**: Remove llama.cpp-vs-VeloxQuant-MLX card comparison from landing page
  ([#241](https://github.com/rajveer43/VeloxQuant-MLX/pull/241),
  [`9256347`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9256347e55da10be5c81b96999019a15822ae2a7))

- **landing**: Remove method picker section from landing page
  ([#241](https://github.com/rajveer43/VeloxQuant-MLX/pull/241),
  [`9256347`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9256347e55da10be5c81b96999019a15822ae2a7))

- **landing**: Rewrite landing page copy for a non-technical audience
  ([#241](https://github.com/rajveer43/VeloxQuant-MLX/pull/241),
  [`9256347`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9256347e55da10be5c81b96999019a15822ae2a7))

- **landing**: Tighten hero copy on landing page
  ([#241](https://github.com/rajveer43/VeloxQuant-MLX/pull/241),
  [`9256347`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9256347e55da10be5c81b96999019a15822ae2a7))

- **readme**: Swap banner for app-icon-matching logo, trim stale copy
  ([`e9290e1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e9290e1e15ff62deece27d3a30efc3eed1b77f9e))


## v0.56.0 (2026-08-21)

### Code Style

- Fix ruff-format violation in mac_recommender.py
  ([#240](https://github.com/rajveer43/VeloxQuant-MLX/pull/240),
  [`f2eb44a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f2eb44a069cb8d2e9f994de3fd9915a644da64ea))

### Documentation

- **readme**: Add RocketKV, fix stale method counts and AnchorKV link
  ([#240](https://github.com/rajveer43/VeloxQuant-MLX/pull/240),
  [`f2eb44a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f2eb44a069cb8d2e9f994de3fd9915a644da64ea))

### Features

- **rocketkv**: Add RocketKV two-stage KV cache compression
  ([#240](https://github.com/rajveer43/VeloxQuant-MLX/pull/240),
  [`f2eb44a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f2eb44a069cb8d2e9f994de3fd9915a644da64ea))


## v0.55.0 (2026-08-21)

### Features

- **mac_recommender**: Extend model classes and RAM tiers to real-world scale
  ([`13c7b33`](https://github.com/rajveer43/VeloxQuant-MLX/commit/13c7b3356d5dd26597fbd691925fa95297046f06))


## v0.54.1 (2026-08-21)

### Bug Fixes

- **docs-site**: Bump joi and http-proxy-middleware to patched versions
  ([`4e2d46f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4e2d46f99df7ef7ced70b9278ecde82b21da4713))


## v0.54.0 (2026-08-21)

### Features

- **landing**: Add VeloxQuant Studio waitlist section and fix calc URL leak
  ([`d18556b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d18556bd55fc7f5f2a5da5ca01bc8b918481e453))


## v0.53.0 (2026-08-20)

### Bug Fixes

- **anchorkv**: Resolve ruff-format and link-check CI failures
  ([#238](https://github.com/rajveer43/VeloxQuant-MLX/pull/238),
  [`51b45ac`](https://github.com/rajveer43/VeloxQuant-MLX/commit/51b45ace5f74c2bce227ddd69f66340f0948d684))

### Features

- **anchorkv**: Add AnchorKV anchor-residual KV cache compression
  ([#238](https://github.com/rajveer43/VeloxQuant-MLX/pull/238),
  [`51b45ac`](https://github.com/rajveer43/VeloxQuant-MLX/commit/51b45ace5f74c2bce227ddd69f66340f0948d684))


## v0.52.1 (2026-08-19)

### Bug Fixes

- **svdq**: Implement paper's real 8-group bit schedule, guard against small-rank truncation
  ([`579fb8f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/579fb8fc0397a2d26875a6ad5f68d7713e73db75))

### Code Style

- Fix ruff formatting in test_svdq_cache.py
  ([`1e32922`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1e3292257c09cd24379a78b61d370d4d801c16e1))


## v0.52.0 (2026-08-19)

### Features

- **bench**: Add H2O and TOVA as Q-Filters comparison arms
  ([#235](https://github.com/rajveer43/VeloxQuant-MLX/pull/235),
  [`bd816e2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bd816e2efaf8e1863aee3effaa5453991a0aebc7))

### Testing

- **qfilters**: Pin fallback chunk-dependence and budget safety
  ([#235](https://github.com/rajveer43/VeloxQuant-MLX/pull/235),
  [`bd816e2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bd816e2efaf8e1863aee3effaa5453991a0aebc7))


## v0.51.1 (2026-08-19)

### Bug Fixes

- **ci**: Stop the link checker failing on network flakiness
  ([#234](https://github.com/rajveer43/VeloxQuant-MLX/pull/234),
  [`806e2a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/806e2a6971e576570dac13875e081235d12de5c3))

- **docs**: Correct two README links that 404ed, and check links in CI
  ([#234](https://github.com/rajveer43/VeloxQuant-MLX/pull/234),
  [`806e2a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/806e2a6971e576570dac13875e081235d12de5c3))

- **site**: Redirect docs paths missing the /docs prefix instead of 404ing
  ([#234](https://github.com/rajveer43/VeloxQuant-MLX/pull/234),
  [`806e2a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/806e2a6971e576570dac13875e081235d12de5c3))

### Build System

- **deps**: Bump body-parser from 1.20.5 to 1.20.6 in /docs-site
  ([#225](https://github.com/rajveer43/VeloxQuant-MLX/pull/225),
  [`58881a5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/58881a5e00cbf21db081df74a47142c350013c9a))

- **deps**: Bump shell-quote from 1.8.4 to 1.10.0 in /docs-site
  ([#227](https://github.com/rajveer43/VeloxQuant-MLX/pull/227),
  [`7bfbbe0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7bfbbe0e7baed58b377421eeb7b92c03c1742b94))

- **deps**: Bump svgo from 3.3.3 to 3.3.4 in /docs-site
  ([#224](https://github.com/rajveer43/VeloxQuant-MLX/pull/224),
  [`d15a3b5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d15a3b50ecca64bdf39a6c801b0f3859aefaa1c4))

- **deps**: Bump webpack-dev-server from 5.2.4 to 5.2.6 in /docs-site
  ([#226](https://github.com/rajveer43/VeloxQuant-MLX/pull/226),
  [`546ba0c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/546ba0cbdc64a08ab9f745c38ec9260ce8115329))

- **deps**: Bump websocket-driver from 0.7.4 to 0.7.5 in /docs-site
  ([#233](https://github.com/rajveer43/VeloxQuant-MLX/pull/233),
  [`ee13ec5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ee13ec5eff32818f5f8bed30ff8aceb28fc10f4c))

### Documentation

- Drop oMLX from the comparison, keep llama.cpp and plain mlx_lm
  ([#234](https://github.com/rajveer43/VeloxQuant-MLX/pull/234),
  [`806e2a6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/806e2a6971e576570dac13875e081235d12de5c3))


## v0.51.0 (2026-08-18)

### Build System

- **deps**: Bump brace-expansion from 1.1.15 to 1.1.18 in /docs-site
  ([#222](https://github.com/rajveer43/VeloxQuant-MLX/pull/222),
  [`59a208c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/59a208cd3c6af6eb6f78e1a295490a0cdfb7119b))

- **deps**: Bump postcss from 8.5.15 to 8.5.26 in /docs-site
  ([#223](https://github.com/rajveer43/VeloxQuant-MLX/pull/223),
  [`f4dc708`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f4dc708dedbd353bc64f0122197d2396b331ac3c))

### Documentation

- **blog**: The needle was the easy part -- RULER beyond NIAH
  ([#232](https://github.com/rajveer43/VeloxQuant-MLX/pull/232),
  [`b7eb1ee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7eb1ee49acf3d08e13b685e11a35cd4ab04bbc8))

- **qfilters**: Report the non-NIAH RULER results and correct the gap claim
  ([#232](https://github.com/rajveer43/VeloxQuant-MLX/pull/232),
  [`b7eb1ee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7eb1ee49acf3d08e13b685e11a35cd4ab04bbc8))

### Features

- **bench**: RULER task categories beyond NIAH for Q-Filters
  ([#232](https://github.com/rajveer43/VeloxQuant-MLX/pull/232),
  [`b7eb1ee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7eb1ee49acf3d08e13b685e11a35cd4ab04bbc8))

- **bench**: RULER task categories beyond NIAH for Q-Filters (#177)
  ([#232](https://github.com/rajveer43/VeloxQuant-MLX/pull/232),
  [`b7eb1ee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7eb1ee49acf3d08e13b685e11a35cd4ab04bbc8))

### Testing

- **ruler**: Probe whether chunked prefill rescues Q-Filters on VT
  ([#232](https://github.com/rajveer43/VeloxQuant-MLX/pull/232),
  [`b7eb1ee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7eb1ee49acf3d08e13b685e11a35cd4ab04bbc8))

- **ruler**: Raw results for the four non-NIAH RULER categories on Qwen2.5-7B
  ([#232](https://github.com/rajveer43/VeloxQuant-MLX/pull/232),
  [`b7eb1ee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7eb1ee49acf3d08e13b685e11a35cd4ab04bbc8))

- **ruler**: Record actual prefilled token counts per task and context
  ([#232](https://github.com/rajveer43/VeloxQuant-MLX/pull/232),
  [`b7eb1ee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7eb1ee49acf3d08e13b685e11a35cd4ab04bbc8))

- **ruler**: Verify the arms compress equally before reading the CWE spread
  ([#232](https://github.com/rajveer43/VeloxQuant-MLX/pull/232),
  [`b7eb1ee`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b7eb1ee49acf3d08e13b685e11a35cd4ab04bbc8))


## v0.50.2 (2026-08-18)

### Bug Fixes

- **qfilters**: Derive head_dim for Qwen and validate at 7B (#176)
  ([#230](https://github.com/rajveer43/VeloxQuant-MLX/pull/230),
  [`bc9cb4f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/bc9cb4fb0c492dea9d1fe92baf4305d057542513))

### Build System

- **deps**: Bump authlib from 1.7.0 to 1.7.1
  ([#216](https://github.com/rajveer43/VeloxQuant-MLX/pull/216),
  [`2e5f7d4`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2e5f7d4eccc5d68adbf5749af7abeadb57c9d611))

- **deps**: Bump fast-uri from 3.1.2 to 3.1.5 in /docs-site
  ([#219](https://github.com/rajveer43/VeloxQuant-MLX/pull/219),
  [`e112723`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e1127230d50a44be28cc8a8d0a90defbb30344ab))

- **deps**: Bump gradio from 6.13.0 to 6.15.1
  ([#208](https://github.com/rajveer43/VeloxQuant-MLX/pull/208),
  [`4abd88c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4abd88ca0ce76af3ae6cec399262a0a75c502ea4))

- **deps**: Bump idna from 3.13 to 3.15
  ([#215](https://github.com/rajveer43/VeloxQuant-MLX/pull/215),
  [`21ea5c1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/21ea5c1b808fae1a9a9d29de2cf43a7f421894f5))

- **deps**: Bump joserfc from 1.6.4 to 1.6.8
  ([#211](https://github.com/rajveer43/VeloxQuant-MLX/pull/211),
  [`4ea2cca`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4ea2cca0ec8911662c16fc15170d72a1a5d25dcf))

- **deps**: Bump js-yaml from 3.14.2 to 3.15.1 in /docs-site
  ([#220](https://github.com/rajveer43/VeloxQuant-MLX/pull/220),
  [`396634d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/396634daa2c050ca9633dac3862703665791cc5a))

- **deps**: Bump mcp from 1.27.0 to 1.28.1
  ([#209](https://github.com/rajveer43/VeloxQuant-MLX/pull/209),
  [`e542da7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e542da75dc8ecda81d1cdd0da470f6d15aa5ddd1))

- **deps**: Bump nanoid from 3.3.12 to 3.3.18 in /docs-site
  ([#218](https://github.com/rajveer43/VeloxQuant-MLX/pull/218),
  [`b4dfde3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b4dfde3ec6ffe16c609b3e826c7c29eb923799fd))

- **deps**: Bump pydantic-settings from 2.14.0 to 2.14.2
  ([#210](https://github.com/rajveer43/VeloxQuant-MLX/pull/210),
  [`a9491c1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a9491c1d3630a67c665d865a5308491914f90d63))

- **deps**: Bump python-multipart from 0.0.26 to 0.0.31
  ([#214](https://github.com/rajveer43/VeloxQuant-MLX/pull/214),
  [`288c50b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/288c50ba1be0a5c1cd84dae57489efd21c059f5f))

- **deps**: Bump starlette from 1.0.0 to 1.3.1
  ([#212](https://github.com/rajveer43/VeloxQuant-MLX/pull/212),
  [`47135f6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/47135f68714b5e5631d94eb874fe0a7a2b26ffff))

- **deps**: Bump urllib3 from 2.6.3 to 2.7.0
  ([#217](https://github.com/rajveer43/VeloxQuant-MLX/pull/217),
  [`3d2ecbb`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3d2ecbb9acac0c91140b1ad8ae9c74b18035fb68))

### Continuous Integration

- **release**: Collapse merge bursts into one release run
  ([#213](https://github.com/rajveer43/VeloxQuant-MLX/pull/213),
  [`99c04db`](https://github.com/rajveer43/VeloxQuant-MLX/commit/99c04dbe6d6a044514d36672f2eba38340c29eeb))

### Documentation

- Rewrite README prose in a first-person engineering voice
  ([#221](https://github.com/rajveer43/VeloxQuant-MLX/pull/221),
  [`ecbe1e0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ecbe1e0db012e2ee53c3575988cfc0c12ccd16c0))

### Testing

- **rotation**: Pin bare-m Hadamard behaviour to the installed MLX
  ([#231](https://github.com/rajveer43/VeloxQuant-MLX/pull/231),
  [`9726875`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9726875649955d5d3c8a2c9f6038190a82303d13))


## v0.50.1 (2026-08-18)

### Bug Fixes

- **landing**: Match the test-count format the release sync rewrites
  ([#207](https://github.com/rajveer43/VeloxQuant-MLX/pull/207),
  [`90cc805`](https://github.com/rajveer43/VeloxQuant-MLX/commit/90cc8054f2c89a1082e9b277a48151346f5b82e5))

### Documentation

- **readme**: Surface security and governance policies, trim badge wall
  ([#207](https://github.com/rajveer43/VeloxQuant-MLX/pull/207),
  [`90cc805`](https://github.com/rajveer43/VeloxQuant-MLX/commit/90cc8054f2c89a1082e9b277a48151346f5b82e5))


## v0.50.0 (2026-08-17)

### Build System

- **deps**: Bump cryptography from 47.0.0 to 50.0.0
  ([#204](https://github.com/rajveer43/VeloxQuant-MLX/pull/204),
  [`346b54d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/346b54dd19de373c04cc7ecd5ea9799737a5e1fc))

- **deps**: Bump pillow from 12.2.0 to 12.3.0
  ([#203](https://github.com/rajveer43/VeloxQuant-MLX/pull/203),
  [`88f633a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/88f633a6c1695f5849189e1d2b6e1891d27da6c4))

- **deps**: Bump pyjwt from 2.12.1 to 2.13.0
  ([#202](https://github.com/rajveer43/VeloxQuant-MLX/pull/202),
  [`0dbd9db`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0dbd9dbdb1a70674dfa73ae533b89686c87a6cf6))

### Documentation

- **cache**: Review SnapKV RoPE position semantics vs. paper (#188)
  ([#200](https://github.com/rajveer43/VeloxQuant-MLX/pull/200),
  [`14fb58b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/14fb58bcf1169c67420a52787976249b65cd2a17))

- **cache**: Review StreamingLLM RoPE position semantics vs. paper (#189)
  ([#199](https://github.com/rajveer43/VeloxQuant-MLX/pull/199),
  [`ae38052`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ae38052873ea1810f5dbbbda2ca77df775f8a94b))

- **knorm**: Measure real-model perplexity for L2Norm after RoPE fix (#190)
  ([#205](https://github.com/rajveer43/VeloxQuant-MLX/pull/205),
  [`3c6de43`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3c6de43d578b6a5e8bac8257db1a853dfb9ae97f))

### Features

- **landing**: Lead with unqualified metrics, resequence hero caveats
  ([#206](https://github.com/rajveer43/VeloxQuant-MLX/pull/206),
  [`ba085b2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ba085b2db9a60b0c61f6f13e13b898d913f0f362))


## v0.49.4 (2026-08-15)

### Performance Improvements

- **qfilters**: Wire fused Metal eviction kernels into the cache hot path
  ([#197](https://github.com/rajveer43/VeloxQuant-MLX/pull/197),
  [`297ab04`](https://github.com/rajveer43/VeloxQuant-MLX/commit/297ab04cca776396eff2a2a87d51662896805a4a))


## v0.49.3 (2026-08-15)

### Bug Fixes

- **cache**: Generalize RoPE offset fix to TOVA cache; audit H2O (#175)
  ([#196](https://github.com/rajveer43/VeloxQuant-MLX/pull/196),
  [`6cef57b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6cef57bbd75f08dadd4263733798ba8ac46ad00b))


## v0.49.2 (2026-08-15)

### Bug Fixes

- **cache**: Generalize RoPE offset fix to L2Norm cache (#174)
  ([#195](https://github.com/rajveer43/VeloxQuant-MLX/pull/195),
  [`0241a5d`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0241a5d4eb1f6be894604aaeca97f2b80415fc62))


## v0.49.1 (2026-08-14)

### Performance Improvements

- **qfilters**: Vectorize the per-(B, H) eviction loop
  ([`701388c`](https://github.com/rajveer43/VeloxQuant-MLX/commit/701388ca36b221795d4c876bcf74c72ddae7311e))


## v0.49.0 (2026-08-14)

### Bug Fixes

- **cache**: Correct RoPE offset after eviction in SnapKV and StreamingLLM
  ([`e4186f7`](https://github.com/rajveer43/VeloxQuant-MLX/commit/e4186f7f6a9c0429bfb169ca21a7b84ca06517f5))

- **docs**: Use MDX comment syntax for the blog truncation marker
  ([`8669596`](https://github.com/rajveer43/VeloxQuant-MLX/commit/8669596cbed18325407c95931ea05420f7c9ec63))

- **qfilters**: Correct RoPE offset after eviction, measure real perplexity
  ([`cf9a255`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cf9a2552024d0c24c579f05ba98ee0581e6c52f7))

### Code Style

- Apply ruff format to Q-Filters markdown code blocks
  ([`0b023d2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0b023d2c17a80855be93fbe955e2a787ff452c88))

### Documentation

- **blog**: Add Q-Filters real-model investigation write-up
  ([`570b7e2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/570b7e27731e3afca4272656918a9cb3fdd783bb))

- **changelog**: Record the SnapKV/StreamingLLM RoPE offset fix
  ([`2d93a41`](https://github.com/rajveer43/VeloxQuant-MLX/commit/2d93a411c4b4317746dc912dbd98c8401725b099))

### Features

- **qfilters**: Paper-faithful query-SVD calibration + fused Metal kernels
  ([`3cc4142`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3cc41429c4d9f84fca7fb7a0dff33e0888e845c5))

### Testing

- **qfilters**: Add TTFT, throughput and NIAH harness vs SnapKV/StreamingLLM
  ([`a600927`](https://github.com/rajveer43/VeloxQuant-MLX/commit/a60092748b3058d1d72799268035b3abed1b8551))

- **qfilters**: Validate query-SVD calibration on real trained models
  ([`3fa0c60`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3fa0c60d539b21524643fd1ab223c2ce41ccf940))


## v0.48.5 (2026-08-13)

### Code Style

- Apply ruff 0.16.3 formatting to CAM docs and tests
  ([`445d0c0`](https://github.com/rajveer43/VeloxQuant-MLX/commit/445d0c0b22a96085b564d8729295ce22bbb7a77b))

### Testing

- Fix two release-workflow failures on master
  ([`cd5aa6f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cd5aa6f119b26bd86408cbfcc888eb87c8ae7fe3))


## v0.48.4 (2026-08-13)

### Code Style

- Apply ruff 0.16.3 formatting to cache/base.py
  ([`088334a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/088334a1a0b9724f3b796a68a4de74f22775793b))


## v0.48.3 (2026-08-13)


## v0.48.2 (2026-08-13)

### Code Style

- Satisfy ruff 0.16.3 format across the AdaKV changes
  ([`7000e98`](https://github.com/rajveer43/VeloxQuant-MLX/commit/7000e9801e5b22d32b0c38f1be3b1b814f3ff558))


## v0.48.1 (2026-08-13)

### Bug Fixes

- **kvquant**: Correct outlier selection, decode protection, and add sink-aware quantization
  ([`24fad52`](https://github.com/rajveer43/VeloxQuant-MLX/commit/24fad5281ab1e6ad39db16b1ab7ea139720b2c3f))


## v0.48.0 (2026-08-12)

### Documentation

- **kivi**: Correct stale register-caching note in channel kernel
  ([`1a23cd3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1a23cd36d7c715864b46555092139aa708c70d84))

### Features

- **kivi**: Fused Metal kernel for asymmetric group quantization
  ([`0aeeead`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0aeeead8717d4ff5175800ea70bc32d362f0a8cb))

### Performance Improvements

- **kivi**: Split into layout-specific kernels, drop the transpose
  ([`3b3eca6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/3b3eca67cc3ecf328a1e678d480b03e8c3e1bc8d))


## v0.47.1 (2026-08-12)

### Bug Fixes

- **kivi**: Buffer residual to group_size-aligned flushes
  ([#162](https://github.com/rajveer43/VeloxQuant-MLX/pull/162),
  [`d8922a8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/d8922a84652146e9c8ff81c62c9cb99dc210693b))

### Documentation

- **landing**: Rewrite the method picker for a non-expert audience
  ([`efb1ca3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/efb1ca3bcc832cf702180ee7e988903d52315ff9))

### Testing

- **kivi**: Cover the documented model geometries; fill in the docs table
  ([`cbaef08`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cbaef08abfca3780fce987350c40a266199eb241))


## v0.47.0 (2026-08-11)

### Documentation

- **landing**: Rewrite the playground for a non-expert audience
  ([`052df5a`](https://github.com/rajveer43/VeloxQuant-MLX/commit/052df5adcb6d7c3da9940a95273b1f9fb4771a06))

### Features

- **landing**: Add GoatCounter privacy-friendly analytics
  ([`8977926`](https://github.com/rajveer43/VeloxQuant-MLX/commit/897792686d260ec43c1d777ad92a2a18ebb38b44))


## v0.46.0 (2026-08-11)

### Bug Fixes

- **pyproject**: Point Documentation URL at the Netlify docs site
  ([`06300d9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/06300d968cc241fe67d6355b1b7edced58db4664))

- **registry**: Distinguish not-trimmable from crash-tier, unblocking releases
  ([`c90c3de`](https://github.com/rajveer43/VeloxQuant-MLX/commit/c90c3de2e81d7ab87f5a857dea7b2b2aef9098d2))

- **release**: Sync the landing hero badge to the real markup, not a dead main.js pattern
  ([`eef8a32`](https://github.com/rajveer43/VeloxQuant-MLX/commit/eef8a3274e2ac53f800826b5b3ee9e6bccd0e068))

### Code Style

- Satisfy ruff format on the new docs page and a pre-existing test
  ([`1a9f16b`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1a9f16b096ab8aebb84bfcde7aa7d81eef689fbe))

### Documentation

- **readme**: Condense method library, tighten caveats, add project context
  ([`b2efe24`](https://github.com/rajveer43/VeloxQuant-MLX/commit/b2efe24c3cb0f0843050c26ecb3431a2712dadb5))

- **readme**: Drop SmolLM2-135M from benchmark tables
  ([`5f3d37f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/5f3d37f06c10a5ac5705a3d4e53e65581b4be9de))

- **readme**: Loosen research-paper-dense prose into plain developer language
  ([`515db67`](https://github.com/rajveer43/VeloxQuant-MLX/commit/515db6793b3186bd412f015ab906991e0c68f9de))

- **transfer**: Correct the Metal kernel speedup, 12.9x was not reproducible
  ([`1ff8e42`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1ff8e42451ec866a39704d15bba3652124100af1))

### Features

- **landing**: Add FAQ section, drop SmolLM2-135M from benchmark table
  ([`2693639`](https://github.com/rajveer43/VeloxQuant-MLX/commit/26936395ce7146e89bbde836c41f9dc89ab54157))

- **transfer**: Cross-model KV cache transfer via closed-form ridge mapper
  ([`f3fdf3f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f3fdf3ff37d2e71b3e4c8b86786de0fcb1ca99a2))


## v0.45.0 (2026-08-10)

### Features

- **keyformer**: Annealing, RoPE remap, fused Metal kernel, real-model validation
  ([`ab82606`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ab826068c56dc4d726c0f4fa0eff8ea4c82071d7))


## v0.44.4 (2026-08-10)

### Bug Fixes

- **h2o**: Correct RoPE position desync after eviction
  ([`470ab0f`](https://github.com/rajveer43/VeloxQuant-MLX/commit/470ab0fe9f07049082a9191404086a0cda274577))

- **h2o**: Grace period fixes the early-token permanent-freeze bug
  ([`85eb8e5`](https://github.com/rajveer43/VeloxQuant-MLX/commit/85eb8e5e2d5ec98bc50e76a2fbe37d443105b05d))

- **h2o**: Score decay fixes stale-token dominance after grace fixed the freeze
  ([`62f3a72`](https://github.com/rajveer43/VeloxQuant-MLX/commit/62f3a72b52317cab472dbfdd649aa556cbcecd78))

### Performance Improvements

- **h2o**: Fused Metal kernel for the over-budget eviction step
  ([`6f7db91`](https://github.com/rajveer43/VeloxQuant-MLX/commit/6f7db918495a0f1f09732ff9cc6e9e4c7b42332f))

- **h2o**: Vectorize below-budget prefill path, fixing a real crash
  ([`dd3e0b1`](https://github.com/rajveer43/VeloxQuant-MLX/commit/dd3e0b1a15e55dfd31b67548d4a8d54826145550))


## v0.44.3 (2026-08-10)

### Bug Fixes

- **gear**: Wire KCVT base quantizer (per-channel keys, per-token values)
  ([`1aaa312`](https://github.com/rajveer43/VeloxQuant-MLX/commit/1aaa312e3c5b82033562527ae5d2a479634d91e6))

### Code Style

- Apply ruff format to gear PR files
  ([`0d6de55`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0d6de55d653f43962530b31af12b55e84a5952cd))

- Fix ruff format drift in RVQ docs and cache
  ([`9aad459`](https://github.com/rajveer43/VeloxQuant-MLX/commit/9aad4593b9149fe3932e43e3288908cbc3f884b6))

- **amc**: Fix ruff format alignment in doc code blocks
  ([`0ccac92`](https://github.com/rajveer43/VeloxQuant-MLX/commit/0ccac92e3365c297bab0e079ccd780682eb155d4))

### Documentation

- **amc**: Make AMC-adapted algorithm page consumer-focused
  ([`65728d2`](https://github.com/rajveer43/VeloxQuant-MLX/commit/65728d2a690540b1b9d75eedc680d09a3d5f54b0))


## v0.44.2 (2026-08-09)

### Bug Fixes

- **cache**: Store turboquant_rvq keys genuinely packed, not dequantized fp16
  ([`ae04c26`](https://github.com/rajveer43/VeloxQuant-MLX/commit/ae04c26f5ebd48d0bdeb0e709a52233b10441967))

### Documentation

- Correct turboquant_rvq API examples and update benchmark numbers
  ([`4bf0cf3`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4bf0cf3b67fe256f0898510783aa3698ac0255c0))

- Make TurboQuant RVQ page read as a normal feature page
  ([`53069d6`](https://github.com/rajveer43/VeloxQuant-MLX/commit/53069d657fbd589fd1b4c5a43cf1218856ac9772))

- Record turboquant_rvq packed-storage investigation and update roadmap
  ([`884bbd8`](https://github.com/rajveer43/VeloxQuant-MLX/commit/884bbd831c409e24f848a273debb9967d358d170))


## v0.44.1 (2026-08-09)

### Bug Fixes

- **cache**: Default KVCacheConfig method to turboquant_rvq, not turboquant_prod
  ([`f6e9434`](https://github.com/rajveer43/VeloxQuant-MLX/commit/f6e94348b4eb5ffd71b12a13019f0a52a0a8c6d2))


## v0.44.0 (2026-08-09)

### Features

- **release**: Publish to TestPyPI then PyPI via Trusted Publishing (OIDC)
  ([`61d49f9`](https://github.com/rajveer43/VeloxQuant-MLX/commit/61d49f99695fa7ea5db984bf50e2a03c8b20f960))


## v0.43.7 (2026-08-09)

### Bug Fixes

- **ci**: Release.yml re-ran full release steps when nothing actually changed
  ([`828c627`](https://github.com/rajveer43/VeloxQuant-MLX/commit/828c6277f3b181d957ba1e76787e11f0300c35a4))

### Documentation

- **readme**: Replace static status claims with live CI/PyPI badges
  ([`38a4752`](https://github.com/rajveer43/VeloxQuant-MLX/commit/38a47527b07baac38f4c8020fe7f54204935fb24))


## v0.43.6 (2026-08-09)

### Bug Fixes

- **ci**: Release-notes extraction didn't match semantic-release's real heading format
  ([`4344666`](https://github.com/rajveer43/VeloxQuant-MLX/commit/4344666bff7db1707ef17b33c48dda5869e93bf0))


## v0.43.5 (2026-08-09)

### Bug Fixes

- **release**: CHANGELOG.md was never auto-updated; add mode=update + backfill
  ([`cd27c1e`](https://github.com/rajveer43/VeloxQuant-MLX/commit/cd27c1eecd8d09b4b5632f31bf08d3c17103dad9))


## [0.43.4] — 2026-08-09

### Fixed

**Release pipeline had been silently broken since PR #109 (2026-08-08).** `test_mlx_lm_patch.py::test_patch_model_kv_cache_refuses_standalone_method` called `pytest.raises(...)` with no `import pytest` in the file, so it failed with a bare `NameError` rather than a real assertion. This test runs inside `release.yml`'s test-suite gate, so every release run since PR #109 failed at that step -- `pyproject.toml`/`__init__.py`/git tags reached v0.43.2/v0.43.3 from earlier partial runs, but no GitHub Release or CHANGELOG.md entry had been produced for any of it. Fixed by adding the import (PR #117).

Fixing the import surfaced a real bug underneath: `patch_model_kv_cache()` (`veloxquant_mlx/integration/mlx_lm_patch.py`) assigned `model.make_cache` *before* validating the config, so `KVCacheBuilder.for_model()`'s `QuantizerConfigError` for standalone methods (e.g. `"spectral"`) left the model permanently patched with a broken cache hook -- contradicting the function's own documented contract. Fixed by validating/building the cache before assigning the hook (PR #117).

`semantic-release publish` does not create a GitHub Release from scratch -- it only uploads build artifacts to one that already exists. With `--no-vcs-release` on the bump step (this workflow tags and pushes manually), nothing ever created the release object, so `publish` logged a warning and exited 0 without doing anything -- a silent no-op that looked like success. Replaced with `gh release create` (PR #118).

`CHANGELOG.md` had never been auto-updated by any release, ever: `python-semantic-release`'s default changelog mode (`"init"`) only generates a changelog if the target file doesn't already exist, and this file was hand-authored before the first automated release ran. Every release since silently no-op'd on it. Fixed by setting `mode = "update"` and adding the `<!-- version list -->` insertion marker this file was missing.

## [0.43.0] – [0.43.3] — 2026-08-08

Twenty-four bug-fix PRs (#88–#116) merged in one day, none of which reached a GitHub Release or this file until the pipeline fix above (v0.43.4) restored automated changelog generation. Backfilled by hand from the merged PRs' own descriptions.

### Fixed — KV-cache classes

- **`KVQuantKVCache` crashed on first attention call** (#88). Its public `.bits` property was treated by mlx_lm's SDPA dispatcher as a sentinel for the quantized-matmul path, which then failed looking for a nonexistent `.group_size`. Renamed to `.nuq_bits`.
- **`KIVIKVCache` never quantized decode tokens** (#89). `update_and_fetch` compared only the current call's row count against `residual_length`; every decode call has `S == 1`, so the fp16 residual window grew unboundedly instead of staying capped. Fixed by tracking true cumulative offset. `SinkProtectedKVCache` (subclasses `KIVIKVCache`) shared and inherited the fix.
- **`SinkProtectedKVCache` selected sink positions from batch element 0 only** (#90), misprotecting outlier tokens in every other batch element. Sink tracking is now per-batch-element.
- **`SnapKVKVCache` exceeded its budget under mlx_lm's standard chunked prefill** (#91). Prompts longer than one `prefill_step_size` chunk let each chunk compress independently and append, growing retained tokens past `snap_budget`. Later chunks now recompress the full retained-so-far set and replace, not append.
- **17 of 40 eviction/compression cache classes crashed on ordinary generation** (#92) — `AttributeError` on `.state`, hit on the first prefill chunk past `prefill_step_size` — because they never called `super().update_and_fetch(...)`, leaving mlx_lm's base `.keys`/`.values`/`.offset` permanently `None`.
- **`QJLKVCache`/`PolarQuantKVCache` crashed once tokens exceeded configured `capacity`** (#93). `attend()` used an unbounded lifetime counter instead of the buffer's actual capacity-capped live size.
- **`sliding_window` silently produced a fully broken cache for 35+ of 40 methods** (#94). `KVCacheFactory.create()` wrapped any method regardless of whether it implemented the wrapper's expected interface. Now raises `QuantizerConfigError` at creation for incompatible methods.
- **`XQuantCoordinator` and `MiniCacheCoordinator` crashed generation at their configured `max_ctx`** (#95, #96) even in routine use — published segments were never reclaimed after being consumed. Segments now track `reads_remaining` and are reclaimed once every expected reader has fetched them.

### Fixed — Quantizers, allocators, transforms

- **`zipcache_reconstruct` hardcoded `group_size=32`** (#97), silently desyncing dequant grouping whenever `zipcache_group_size` was set to anything else.
- **KVTC entropy coding had no fixed-width fallback** (#98), so `entropy_coding_gain` regularly fell below 1.0 on near-uniform quantized codes.
- **`pyramid_budgets()` exceeded `avg_budget` by up to 17.5% for `beta > 2.0`** (#99). The floor clamp raised sub-floor layers without compensating elsewhere; now uses water-filling renormalization.
- **`water_fill_bits`'s zero-eigenvalue early-exit branch silently dropped `total_bit_budget % d` bits** (#100).
- **`apply_dual_transform_keys`/`queries` silently averaged smooth factors across heads for genuine 3D per-head input** (#102) instead of true per-head math.
- **`allocate_bits_ratequant()` could return bit-widths not in `bit_choices`** for non-contiguous choice sets (#106).
- **`PolarQuantizer` level-1 angles caused severe silent reconstruction corruption** (#109). `arctan2`'s native `(-pi, pi]` range didn't match the level-1 codebook's assumed `[0, 2*pi)` support — roughly half of all level-1 angles were quantized against an all-positive codebook. Affected every `PolarQuantizer` use. Reconstruction MSE in testing dropped from 1.28 to 0.055 at `b=3, d=64` after the fix.
- **`AdaptiveScalarCodebook.observe()` silently dropped calibration rows beyond `n_calib`** within a single call (#110).
- **`is_hadamard_compatible(d)` returned `True` for `d` in `{12, 20, 28}`** (#111), which crash `mx.hadamard_transform` with an uncatchable Metal shader compile failure.

### Fixed — Core, observers, artifacts

- **`NpyArtifactStore` save methods were not atomic** (#107), risking partial-file reads under concurrent `exists()`-then-`save()` construction. Now write-temp-then-`os.replace()`.
- **`DistortionObserver.report()` computed an unweighted mean-of-batch-means MSE** rather than a sample-weighted mean (#108), skewing `mse_ratio` under varying batch sizes.
- **`EncodedVector.memory_bytes()` undercounted usage for outlier-split (composite) quantizers** (#112) by omitting `outlier_idx`.
- **`calibrate_layer_sensitivities()` permanently corrupted `model.make_cache` if the calibration forward pass raised** (#105) — no `try/finally` around the monkey-patch/restore. Same bug class independently found and fixed again in the release-pipeline itself, above (`patch_model_kv_cache`).
- **`allocate_bits_ratequant` (RateQuant)'s bit_choices membership fix** — see Quantizers section above.

### Fixed — DSA

- **`SortedChannelIndex.top_k()` returned duplicate channel indices** (#66/#114) when a channel was lazily re-inserted with a magnitude coincidentally matching its current live value. Fixed by tagging each insert with a monotonically increasing version and comparing `(magnitude, version)` tuples; also fixes unbounded heap growth from the same root cause.

### Changed

- **Inline MSL kernel strings extracted to standalone `.metal` files** (#64/#113). All 19 kernel sources moved from inline Python strings to `veloxquant_mlx/metal/src/*.metal`, read at import time. Pure refactor — `mx.fast.metal_kernel` still JIT-compiles the same source string at call time.

### Docs

- **Documented the `veloxquant_mlx/tests/` vs `tests/non_metal/` split** (#63/#115) — why the two directories exist and can't be merged (`veloxquant_mlx/__init__.py` imports `mlx`, which only installs on Apple Silicon).

### Landing page

- **Removed the "Verifiable, not asserted" (proof-of-maintenance) section** (#101/#103).
- **Aligned landing-page section order and cross-links with the three visitor personas defined in `#scenarios`** (#104/#116): reordered Methods before Quickstart, added persona-entry nav link, method-picker → quickstart tab handoff, compare → benchmarks cross-link, quality-cost mention in the calculator, install micro-CTAs at each persona endpoint, and synced `playground.html`'s independently-drifted nav bar to match `index.html`'s.

## [0.42.0] — 2026-07-27

### Added

**Fused group-affine (KIVI-style) decode + attention Metal kernel** —
`scalar_fused_decode_attend`
(`veloxquant_mlx/metal/_scalar_attend.py`) runs scaled-dot-product
attention directly over an asymmetric group-min/max ("affine")
quantized KV cache: the KIVI / SKVQ / Kitty / group-quant family, where
keys and values are `uint8` codes plus a per-group `(scale, zero)`
pair. It reconstructs `k_hat = code*scale + zero` (per-channel groups)
and `v_hat = code*scale + zero` (per-token groups) in-register inside a
FlashAttention-style online softmax, so no dequantized `K_hat`/`V_hat`
is ever materialized in DRAM.

This is the scalar/group-quant analogue of the existing codebook fused
attends (`_rvq_attend`, `fused_sdpa`, `_rabitq_attend`). It kills the
`dequantize -> DRAM -> SDPA` round-trip the pure-MLX path pays every
decode step; the win compounds with context because the fp16 `K_hat`
grows linearly with `S_kv` while the packed codes stay `16/b` times
smaller. The kv axis is split flash-decoding style across `nsg`
SIMD-groups so single-query decode shapes still fill the GPU (`nsg=8`
tuned on M4), and one compiled kernel serves any `(S_kv, D, g)`.

Measured on Apple M4 (10-core GPU), B=1 H=32 D=128 b=2 g=32 S_q=1, vs.
dequantize -> MLX SDPA: **6.4x at S_kv=512 rising to 12.2x at
S_kv=65536**. Parity max abs error 1.2e-4 — the fp32 softmax
accumulation makes it more accurate than the fp16 baseline it replaces.
Covered by `veloxquant_mlx/tests/metal/test_scalar_attend.py`.

**Mac / RAM method recommender** — `veloxquant_mlx/tools/mac_recommender.py`
plus a `veloxquant recommend` CLI subcommand
(`veloxquant_mlx/cli/recommend.py`) pick a compression method and bit
budget from a given Mac's unified memory and target model/context.

**Interactive landing playground** (`landing/playground.html`) — a
browser-side compression explorer with a Compression Lab and a
benchmark browser, plus a landing page reworked for a general audience.

### Fixed

- **Release automation had been silently skipping every release since
  0.41.0.** `build_command = false` in `pyproject.toml` is rejected by
  python-semantic-release >=10 (it validates as a string), and the
  release workflow discarded the resulting stderr via
  `2>/dev/null || echo ""` — so a hard config error was indistinguishable
  from "nothing to release" and four merged PRs never produced a tag.
  Fixed the value to `""`, and the workflow now fails loudly on any
  version-computation error it cannot identify as a genuine no-release.
- **`major_on_zero = false` alone would have released 1.0.0.** On
  python-semantic-release >=10 staying on `0.x` also requires
  `allow_zero_version = true`; without it the next release computed
  `1.0.0` rather than `0.42.0`, despite no breaking changes.
- Documented `scalar_fused_decode_attend` and `rabitq_prefill_attend`
  (the latter shipped in 0.40.x but was never added to the docs site) in
  the Metal kernels guide and the Metal API reference.
- Install guide: broken `precompute` command corrected; install docs
  consolidated.
- Non-Metal CI no longer imports `mlx` through the package `conftest`;
  recommender tests moved out of the package tree.
- Release workflow installs `mlx-lm`, without which the test gate could
  not import the package it was gating.

## [0.41.0] — 2026-07-20

### Added

**mlx-vlm vision-language model support** —
`patch_vlm_kv_cache(model, config)`
(`veloxquant_mlx/integration/mlx_vlm_patch.py`) wires VeloxQuant caches
into mlx-vlm models (Qwen2-VL, LLaVA, …). Verified against mlx-vlm
0.6.5: the single-prompt generate path builds its cache through
`model.language_model.make_cache()`, and the patch overrides exactly
that hook — the top-level model is left unpatched so mlx-vlm's
batch/session path (whose `to_batch_cache()` rejects foreign cache
types) stays safe. Unlike the text patch, caches are rebuilt fresh on
every `generate()` call, so repeated generations never leak KV state.
Token-eviction methods (`snapkv`, `h2o`, `pyramidkv`, …) emit a
`UserWarning` since image tokens sit in the prompt prefix and can be
evicted. 8 integration tests, including one driving mlx-vlm's real
`make_prompt_cache`.

### Fixed

- Integration guide "Pattern 2" documented a nonexistent
  `patch_mlx_lm` function with a nonexistent `bits=` kwarg; it now
  shows the real `patch_model_kv_cache` API.
- README badges: stale test count (now 1417 passing, verified by a
  full-suite run) and stale changelog version; removed the downloads
  badge and download-count claim.

## [0.40.0] — 2026-07-19

### Added

**Fused RaBitQ asymmetric Metal kernel pipeline** — three new kernels
form a fully GPU-resident path for a 1-bit-key / 4-bit-value cache:

- `rabitq_fused_attend` (`veloxquant_mlx/metal/_rabitq_attend.py`) —
  single-dispatch attention: keys scored from packed sign bits via
  XOR + popcount, online softmax split across 8 SIMD-groups
  (flash-decoding style), values gathered from a scalar codebook. No
  dequantized K or V is ever materialized. Measured 1.10–1.78× vs the
  dequantize+SDPA baseline (D=128, 8 heads, S_kv=512–8192, Apple M4).
- `rabitq_encode` (`_rabitq_encode.py`) — fused rotate + binarize +
  bit-pack + L1 magnitude in one dispatch; `simd_ballot` turns each
  SIMD-group's 32 sign predicates into 4 packed bytes in a single
  instruction. 6× vs the numpy round-trip at N=32768.
- `rabitq_pack_values` (`_rabitq_values.py`) — two 4-bit value indices
  per byte; the attend kernel reads nibbles natively (auto-detected
  from the v_idx shape) with bit-identical outputs, halving value-cache
  memory and bandwidth.

63 new parity tests (`tests/metal/test_rabitq_{attend,encode,values}.py`),
including an end-to-end encode→attend test and packed-vs-unpacked
bit-exactness. Benchmarks: `scripts/metal_rabitq_attend_bench.py`,
`scripts/metal_rabitq_encode_bench.py`.

## [0.39.1] — 2026-07-17

### Fixed

**Metal dispatch bug — VecInfer's fused encode+decode kernels silently
dropped most/all tokens.** `vecinfer_encode_decode_metal` and
`vecinfer_encode_decode_simple_metal` (`veloxquant_mlx/metal/_vecinfer.py`)
launch one `D`-wide threadgroup per token, but their Metal dispatch passed
`grid=(n_tokens, 1, 1)` — `mx.fast.metal_kernel`'s `grid` argument is
specified in **threads**, not threadgroups, so this silently truncated to
`floor(n_tokens / D)` threadgroups (zero whenever `n_tokens < D`). Every
token beyond that count kept its uninitialized output-buffer contents
instead of a real reconstruction or codebook index. This affected every
VecInfer Metal-accelerated encode/decode call, not only the specific
cross-kernel-reuse case the regression tests happened to catch. Fixed by
dispatching `n_tokens * D` threads, matching every other kernel in
`veloxquant_mlx/metal/`. `test_vecinfer_fused_sdpa.py` and
`test_vecinfer_metal_parity.py` (5 failing tests) now pass.

**Silent sink-token eviction when `n_sink >= budget`.** `init_pyramid_state`,
`init_squeeze_state`, `init_chunkkv_state`, and `init_curdkv_state`
(`veloxquant_mlx/quantizers/{pyramidkv,squeeze,chunkkv,curdkv}.py`) accepted
degenerate sink/budget configurations that leave no evictable room, silently
evicting tokens documented as sink-protected. `h2o`/`tova` already guarded
this (see 0.39.0's `a78cd7f`); the same `n_sink < budget` check is now
applied to these four siblings, with matching regression tests.

## [0.38.0] — 2026-07-14

### Venue exception (read first)

**AMC-adapted is the second method in VeloxQuant-MLX (2 of 40) that does not
trace to a verified peer-reviewed venue** — the first was NestedKV-adapted
(v0.37.0, below). AMC (arXiv:2607.10109) is a bare single-revision preprint
(submitted 2026-07-11, no Comments/journal-ref field), live-verified 3 days
later on 2026-07-14. It ships anyway as a **second one-time, user-directed
exception** to this repo's standing venue-verification rule. The next method
survey reverts to requiring a verified venue — this is not a new standing
precedent. The paper is also filed under `cs.IR` (Information Retrieval), an
unusual category for what is fundamentally a hardware architecture paper —
noted as a minor oddity, not a disqualifier.

### Scope cut (read first)

**Roughly half of AMC's source paper (Sections IV-V: 45nm CMOS RTL, Verilog
clock-gating, the Precision-Gated Systolic Array, the Narrow-Width SRAM
write-back buffer, all pJ/µJ energy figures, the EDAP/Pareto silicon
comparisons) is entirely out of scope for this software port.**
VeloxQuant-MLX is a pure-software MLX library with no RTL/silicon layer to
target — none of that half is implemented. Only Section II-A (the software
saliency engine) and Section III (rank/precision scaling math), plus
Algorithm 1 Phase I's offline SVD/PCA channel-order calibration, are ported.

### Added — AMC-adapted saliency-driven tiered rank + precision (`method="amc"`)

The library's 40th method, and the first whose family is "adaptive
rank+precision" rather than "eviction" — no token is ever dropped. Every
rank-adaptive method already in the repo (Palu) and every bit-width-adaptive
method (KIVI, SKVQ, RateQuant) adapts **one** axis; AMC is the first to drive
**both** rank and bit-width from a **single** per-token L1-norm saliency
score, via three discrete tiers (High: rank 128/16-bit, Mid: rank 43/8-bit,
Low: rank 8/4-bit at head_dim=128). Inspired by "Adaptive Model Compression
(AMC): Saliency-Driven Resource Allocation for Ultra-Low-Power Transformer
Inference" (Hu, Yuan, Hu, Yin, Li, Suchter — Apple; arXiv:2607.10109) —
shipped as "AMC-adapted (VeloxQuant-MLX implementation)," **not a faithful
port**.

- `veloxquant_mlx/quantizers/amc_calibration.py` — `amc_calibrate_channel_order`
  (offline, one-time SVD-based variance-descending channel permutation,
  Algorithm 1 Phase I, reusing the same `mx.linalg.svd` pattern as
  Palu/SVDq), `amc_permute_weights`.
- `veloxquant_mlx/quantizers/amc.py` — `amc_saliency`/`amc_query_aware_saliency`
  (Eq. 1-3), `amc_assign_tiers` (percentile tiering via `dsa.MaxHeap` top-k
  selection), `amc_adaptive_thresholds` (Eq. 4-5, `dsa.RingBuffer`-backed
  trailing-window variance tracking), `amc_apply_rank_mask` (Eq. 6),
  `amc_quantize_tier` (Eq. 7, reuses the shared group quantizer),
  `amc_pack_low_tier` (`dsa.BitPackBuffer`-backed dense 4-bit packing), byte
  helpers.
- `veloxquant_mlx/cache/amc_cache.py` — `AMCKVCache`; every call (prefill or
  decode) scores, tiers, rank-masks, and quantizes every token — no
  eviction ever, stored sequence length always equals tokens seen.
- `veloxquant_mlx/cache/base.py` — `"amc"` added to the method `Literal`;
  `amc_k_high` (0.20), `amc_k_mid` (0.30), `amc_use_query_saliency` (False),
  `amc_query_alpha` (0.5), `amc_adaptive_thresholds` (False),
  `amc_threshold_window` (64), `amc_gamma` (0.1), `amc_calib_variance`
  (None), `amc_group_size` (32) config fields; factory branch;
  unknown-method error string extended.
- 51 tests (9 calibration + 23 quantizer + 19 cache,
  `veloxquant_mlx/tests/quantizers/test_amc_calibration.py` +
  `veloxquant_mlx/tests/quantizers/test_amc.py` +
  `veloxquant_mlx/tests/cache/test_amc_cache.py`) and a deterministic
  offline benchmark (`benchmark_scripts/benchmark_amc.py` +
  `amc_benchmark_results.json`).
- Docs: `docs-site/docs/algorithms/amc.md`, sidebar entry, overview
  table/bullet, changelog entry.

### Honest scope

- **No verified peer-reviewed venue** and **hardware/RTL half of the paper
  out of scope** — see the two sections above.
- **Compression-only, never eviction** — a structurally different family
  from every other eviction method in the repo (H2O, SnapKV, CurDKV,
  NestedKV, and more all drop tokens; AMC never does).
- **Query-aware saliency (Eq. 3) and closed-loop adaptive thresholds (Eq.
  4-5) are opt-in, off by default.** The default path is pure
  magnitude-only scoring (Eq. 1-2), matching the paper's primary reported
  configuration.
- **Offline SVD/PCA channel-order calibration required** for the rank mask
  to be meaningful — `AMCKVCache` does not auto-invoke it; callers must run
  `amc_calibrate_channel_order` themselves before deployment, the same
  category of requirement as Palu/SVDq's calibration step.
- **A real, honestly-reported weakness found during benchmark
  construction**: on activation distributions with no genuine saliency
  signal (uniform magnitude), AMC's fixed percentile tiering comes out
  roughly 100x **worse** in reconstruction MSE than a matched-budget
  uniform baseline — not merely neutral. On the geometry the mechanism is
  designed for (sparse outliers), AMC beats the same baseline by roughly
  8x. Both reported plainly in `benchmark_scripts/benchmark_amc.py`'s
  closing summary, not hidden.
- The paper's own energy/throughput/accuracy numbers (59.2% energy
  reduction, 2.24x throughput, 3.6% accuracy trade-off) are hardware-measured
  on the paper's own 45nm RTL simulation and a specific 3-layer synthetic
  transformer setup (`num-samples=4000, seq-len=32, vocab-size=16`) — not
  reproduced here.

## [0.37.0] — 2026-07-14

### Venue exception (read first)

**NestedKV-adapted is the first method in VeloxQuant-MLX (1 of 39 at the
time) that did not trace to a verified peer-reviewed venue.** Every one of
the prior 38
methods required a live-verified venue before implementation; NestedKV
(arXiv:2605.26678) is still a bare single-revision preprint (submitted
2026-05-26, no Comments/journal-ref field) as of 2026-07-14. It ships anyway
as a **one-time, user-directed exception** to this repo's standing
venue-verification rule. The next method survey reverts to requiring a
verified venue — this is not a new precedent. See
`paper/research/surveys/NEW_METHOD_SURVEY_V21.md` for the full rationale,
including why two prior candidates (KVP/Apple/ICML 2026, KQ-SVD) were
rejected first — one for requiring shipped pretrained weights, one for a
venue claim that failed independent re-verification.

### Added — NestedKV-adapted multi-scale ensembled prefill eviction (`method="nestedkv"`)

The library's 39th method, joining the token-eviction family (H2O, SnapKV,
CurDKV, PyramidKV, Keyformer, MorphKV, KVzip, and more). Every existing
eviction method scores a token from **one** importance signal. NestedKV's
axis: keep **three** parallel key-only continuum-memory statistics —
stable/global, episodic/block-local, current/recent-window — score every
token's anomaly against each independently, and combine the three rankings
via a training-free **head-adaptive blend** (which scale is most
discriminative on this head) and a per-token **surprise-gated route** (route
to the single strongest scale when the three disagree, instead of
averaging). Inspired by "NestedKV: Nested Memory Routing for Long-Context KV
Cache Compression" (Chen, Liu, Gao, Fan, Wang, Chu, Lin, Hu; arXiv:2605.26678)
— shipped as "NestedKV-adapted (VeloxQuant-MLX implementation)," **not a
faithful port**.

- `veloxquant_mlx/quantizers/nestedkv.py` — `NestedKVState`, `nestedkv_score`
  (one-shot per-head anomaly scoring over the full prefill sequence),
  `nestedkv_allocate_head_budgets` (cross-head budget competition, the
  paper's component 5), `nestedkv_compress_prefill`, `nestedkv_append_decode`,
  byte helpers.
- `veloxquant_mlx/cache/nestedkv_cache.py` — `NestedKVKVCache`, mirroring
  `SnapKVKVCache`'s prefill-once/decode-append phase split (not H2O's/
  CurDKV's per-step loop); zero-pads ragged per-head outputs (the first
  method here with legitimately unequal per-head token counts, found while
  fixing an `mx.stack` shape-mismatch during test-writing) purely for
  tensor-stacking — byte accounting is computed from each head's true,
  unpadded state.
- `veloxquant_mlx/cache/base.py` — `"nestedkv"` added to the method
  `Literal`; `nestedkv_budget` (512), `nestedkv_n_sink` (4),
  `nestedkv_window` (64), `nestedkv_beta` (3.0), `nestedkv_tau` (0.60),
  `nestedkv_kappa` (10.0), `nestedkv_safeguard_alpha` (0.20) config fields;
  factory branch; unknown-method error string extended.
- 47 tests (30 quantizer + 17 cache,
  `veloxquant_mlx/tests/quantizers/test_nestedkv.py` +
  `veloxquant_mlx/tests/cache/test_nestedkv_cache.py`) and a deterministic
  offline benchmark (`benchmark_scripts/benchmark_nestedkv.py` +
  `nestedkv_benchmark_results.json`).
- Docs: `docs-site/docs/algorithms/nestedkv.md`, sidebar entry, overview
  table/bullet, changelog entry, cross-link from `curdkv.md`.

### Honest scope

- **No verified peer-reviewed venue** — see the venue exception above.
- **One-shot prefill compression; the cache is NOT bounded during decode.**
  The paper's own design (Appendix A) computes scores, blend weights, and
  surprise gates once at the end of prefill; decoded tokens are appended
  normally, never rescored or evicted. A faithful port of the paper's actual
  design, not a shortcut — but a real structural difference from every
  other eviction method in the repo (H2O, CurDKV, StreamingLLM all stay
  bounded through decode).
- **Gate/blend constants are the paper's own Appendix A defaults**
  (`beta=3.0`, `tau=0.60`, `kappa=10.0`, log-prior `(0.4,0.4,0.2)`,
  `safeguard_alpha=0.20`), not guessed — a stronger fidelity point than most
  adapted methods in this repo get to claim.
- **A structural finding from benchmark construction, not a bug**: at small
  synthetic scale, the head-adaptive blend's min-max normalization can make
  the stable scale's discriminative gap come out near-maximal almost by
  construction regardless of whether it's the actually-relevant signal for
  a given token, and the surprise gate's mean-centered threshold does not
  always fully compensate at that scale. The benchmark's
  `local_episodic_only` geometry shows 0% retention for both NestedKV and
  H2O — reported honestly rather than re-engineered until it matched the
  initial hypothesis. `global_outlier_only` and `recency_only` both show
  NestedKV at 100% retention vs H2O's 0%.
- The paper's own RULER/LongBench/LooGLE/InfiniteBench/MMLU-Pro numbers
  (Qwen3, Llama-3.2 family, NVIDIA L20 GPUs) are the paper's — not
  reproduced here.

## [0.36.0] — 2026-07-13

### Added — CurDKV-adapted value-aware leverage-score eviction (`method="curdkv"`)

The library's 38th method, joining the token-eviction family (H2O, SnapKV,
TOVA, PyramidKV, Keyformer, MorphKV, KVzip, and more). Every existing
eviction method scores a token using only its **key** side (attention-mass,
norm, key-SVD projection, reconstruction reliance) — none of them fold the
**value** vector's own contribution into the retention decision. CurDKV's
axis: build the proxy attention-weighted value block and derive a
**leverage score** from its dominant singular directions, energy-weighted
by singular value, so a token's value contribution — not just its key or
attention-mass profile — decides whether it survives. Inspired by
"Value-Guided KV Compression for LLMs via Approximated CUR Decomposition"
(Sengupta, Chaudhary, Chakraborty; **NeurIPS 2025**, confirmed poster,
arXiv:2509.15038) — shipped as "CurDKV-adapted (VeloxQuant-MLX
implementation)," **not a faithful port**.

- `veloxquant_mlx/quantizers/curdkv.py` — `CurDKVState`, `curdkv_update`,
  `curdkv_get_kv`, byte helpers, and the internal `_leverage_scores`
  estimator, modeled on `quantizers/h2o.py`'s per-head sliding state and
  eviction loop.
- `veloxquant_mlx/cache/curdkv_cache.py` — `CurDKVKVCache`, mirroring
  `H2OKVCache`'s structure line-for-line; prefill and decode go through the
  same eviction loop.
- `veloxquant_mlx/cache/base.py` — `"curdkv"` added to the method
  `Literal`; `curdkv_budget` (512), `curdkv_n_sink` (4), `curdkv_rank_cap`
  (16) config fields; factory branch; unknown-method error string extended.
- 39 tests (23 quantizer + 16 cache,
  `veloxquant_mlx/tests/quantizers/test_curdkv.py` +
  `veloxquant_mlx/tests/cache/test_curdkv_cache.py`) and a deterministic
  offline benchmark (`benchmark_scripts/benchmark_curdkv.py` +
  `curdkv_benchmark_results.json`).
- Docs: `docs-site/docs/algorithms/curdkv.md`, sidebar entry, overview
  table/bullet, changelog entry, cross-link from `h2o.md`.

### Honest scope

- **Key-as-query proxy, not the true query vector** — the same limitation
  H2O/SnapKV/Keyformer/MorphKV/KVzip already document; the cache wrapper
  never sees the model's real query, so the incoming key vector stands in
  for it.
- **An SVD-based, energy-weighted leverage-score estimator, not the
  paper's own CUR sampling algorithm.** Energy-weighting (`l_i = Σⱼ (sⱼ² /
  Σs²) · U[i,j]²`) rather than a hard top-k/bottom-(n−k) split is
  load-bearing: a hard rank cutoff degenerates to uniform leverage whenever
  the retained rank reaches the block size `n` — the left singular vectors
  of a full-rank `[n, k]` block with `k ≥ n` form a complete orthogonal
  basis, and every row of an orthogonal matrix has unit norm by
  construction, erasing the magnitude signal regardless of how small the
  tail singular values actually are.
- **Newly-appended tokens are seeded with their own leverage score, not a
  flat 0.** Unlike H2O's softmax weights (never exactly 0), CurDKV's
  leverage scores can legitimately be exactly 0 for a genuinely
  negligible-value token; a flat-0 seed would let such a token tie forever
  with an already-negligible survivor and let arrival order, not value,
  decide the outcome.
- **Mechanism observable:** on a planted geometry (near-identical keys,
  sharply divergent values), CurDKV retains value-relevant tokens
  preferentially in 8/8 trials across seeds; H2O, given the identical keys,
  cannot tell the classes apart and evicts near-uniformly. Two tokens with
  identical keys but different values provably receive different CurDKV
  scores (`test_identical_keys_different_values_diverge`).
- The benchmark also reports, honestly, that CurDKV retains fewer
  value-irrelevant tokens than H2O on a "correlated" control geometry too —
  not the initially expected null result. This is attributed to H2O's own
  tie-break dynamics in this small-N synthetic regime, not overclaimed as
  general CurDKV dominance; the always-true claim stays scoped to
  planted_value_divergence and the direct same-key/divergent-value test.
- The paper's headline numbers (up to 9.6% higher accuracy than SOTA
  baselines, up to 40% latency reduction under aggressive compression) are
  the paper's, on trained models — not reproduced here.

---

## [0.35.0] — 2026-07-12

### Added — KVTC-adapted local PCA + DP-optimal bit allocation + entropy coding (`method="kvtc"`)

The library's 37th method, joining the low-rank / spectral family (Palu,
SVDq, SpectralQuant). All three existing low-rank methods use a **fixed**
mixed-bit split (a hand-chosen top-25%/75% tier, or a binary signal/noise
cutoff via participation ratio) — none compute a **provably optimal**
allocation for a given total-bit budget, and none can assign **zero bits**
to an individual low-variance component while another component gets more
than the "high" tier. KVTC's axis: given a vector of per-component
variances from a local PCA and a total bit budget, use **dynamic
programming** to choose an integer bit-width per component (including
**0**, i.e. drop the component entirely) that minimizes total expected
distortion — then **entropy-code** the resulting codes for a further
lossless size reduction. Inspired by "KV Cache Transform Coding for
Compact Storage in LLM Inference" (NVIDIA, **ICLR 2026**, accepted poster,
arXiv:2511.01815) — shipped as "KVTC-adapted (VeloxQuant-MLX
implementation)," **not a faithful port**.

- `veloxquant_mlx/allocators/kvtc_dp.py` — `dp_allocate_bits`: DP over
  (component, cumulative budget), reusing `ratequant.py`'s analytic
  `D(v,b) = v·β^(-b)` distortion curve instead of inventing a new one.
- `veloxquant_mlx/quantizers/_entropy_coding.py` — `entropy_encode`/
  `entropy_decode`: dependency-free order-0 Huffman coder (stdlib `heapq`),
  lossless round-trip, code-table cost counted in byte accounting.
- `veloxquant_mlx/quantizers/kvtc.py` — `kvtc_compress`/`kvtc_decompress`:
  local per-sequence PCA (reusing `_quant_utils.py::_truncated_svd`, the
  same helper SVDq/Palu/GEAR share), no fixed-energy truncation (the DP
  allocator decides survivors), `kvtc_fp16_bytes` (realized entropy-coded
  payload) / `kvtc_pre_entropy_bytes` (pre-entropy-coding size).
- `veloxquant_mlx/cache/kvtc_cache.py` — `KVTCKVCache`, fits the PCA basis
  and DP allocation once at prefill and reuses them unchanged for every
  decode step; compresses **both K and V** (mirrors Palu's scope, not
  SVDq's keys-only scope).
- `veloxquant_mlx/cache/base.py` — `"kvtc"` method, `kvtc_bit_budget` (512),
  `kvtc_bit_choices` ((0,1,2,3,4,6,8)), `kvtc_beta` (3.5) config, factory
  branch.

**Honest scope:**
- Local (per-sequence) PCA, not the paper's pre-calibrated global basis —
  the same "fit-locally, no calibration set" limitation SVDq/Palu already
  document.
- The DP allocator optimizes an analytic distortion proxy, not a
  real-activation-fit rate-distortion model — the DP itself is exact; the
  objective it minimizes is the repo's existing Gaussian-quantization
  distortion curve, not one fit on real LLM activation statistics.
- Entropy coding is a real, measured, lossless order-0 Huffman coder — not
  the paper's (possibly more sophisticated) scheme, and never the
  theoretical Shannon-entropy bound.
- **Uniform-variance collapse (pinned):** with equal per-component variance
  and a contiguous `bit_choices` range, the DP-optimal allocation is exactly
  `floor(budget/n)` per component (remainder to the first components) — the
  same allocation a naive uniform splitter would produce. No other collapse
  is claimed — the DP should and does *beat* SVDq's fixed 25/75 split
  whenever variance is non-uniform.
- Mechanism observable = reconstruction MSE/cosine at a matched total byte
  budget: on planted skewed-variance geometry, KVTC's DP allocator reaches
  mean MSE ≈0.027 vs ≈87.6 (fixed-uniform) and ≈84.4 (SVDq-fixed-split); on
  a flat (isotropic) control it is roughly competitive with the
  fixed-uniform baseline, not a dramatic win. Entropy-coding's realized gain
  is modest (≈0.15–0.50 across the sweep), reported plainly.
- Not path-dependent (contrast with the eviction family
  H2O/TOVA/MorphKV/KVzip): the PCA basis and DP allocation are fixed once
  at prefill and reused for every subsequent token — pinned by a
  determinism test.
- The paper's numbers (up to 20×, up to 40× in some regimes, under 1pp
  accuracy loss on LLaMA 3/Mistral NeMo/R1-Qwen2.5 1.5B–70B across
  AIME25/GSM8K/LiveCodeBench/LongBench/MATH-500/MMLU/Qasper/RULER) are the
  paper's, on trained models — not reproduced.

73 new tests (32 allocator + 15 entropy coder + 12 quantizer + 14 cache) and
a deterministic offline benchmark (`benchmark_scripts/benchmark_kvtc.py`).

## [0.34.0] — 2026-07-11

### Added — KVzip-adapted context-reconstruction reliance retention (`method="kvzip"`)

The library's 37th method, joining the proxy-attention eviction family
(SnapKV, H2O, TOVA, PyramidKV, SqueezeAttention, ChunkKV, CaM, Keyformer,
MorphKV). It shares the H2O/TOVA/MorphKV scaffolding but introduces a **new
ranking axis**: every other proxy scorer ranks a stored token by the attention it
receives *from a query* (cumulative for H2O, latest for TOVA, windowed for
MorphKV); KVzip ranks by **reconstruction reliance** — how much the model relies
on a KV pair to *reconstruct its own context* — a **query-agnostic** importance
profile computed once and reused across all future queries. Inspired by "KVzip:
Query-Agnostic KV Cache Compression with Context Reconstruction" (Kim, Kim, Kwon,
Lee, Yun & Song, **NeurIPS 2025 Oral**, arXiv:2505.23416,
github.com/snu-mllab/KVzip) — shipped as "KVzip-adapted (VeloxQuant-MLX
implementation)," **not a faithful port**.

- `veloxquant_mlx/quantizers/kvzip.py` — `KVzipState`, `init_kvzip_state`,
  `kvzip_update` (reconstruction-reliance ranking + protected-sink eviction),
  `kvzip_get_kv`, byte helpers, `_reconstruction_importance` (max proxy-attention
  over the reconstruction probe).
- `veloxquant_mlx/cache/kvzip_cache.py` — `KVzipKVCache`, single-layer, no
  coordinator, no `.bits`, fp16, lazy per-head state, byte-accounting properties.
- `veloxquant_mlx/cache/base.py` — `"kvzip"` method, `kvzip_budget` (512) /
  `kvzip_n_sink` (4) / `kvzip_probe` ("context") config, factory branch.

**Honest scope:**
- `kvzip_probe="latest"` collapses onto TOVA-adapted **bit-for-bit** (pinned by a
  test); **no H2O collapse is claimed** — KVzip recomputes reconstruction reliance
  from the live keep set each step, it never accumulates.
- Key-as-reconstruction-probe proxy (a cache never runs the model to reconstruct
  text), same substitution family as H2O/TOVA/MorphKV-adapted.
- Mechanism observable = reconstruction-critical retention under a reconstruction
  shift: cumulative H2O retains ~0.017 of the reconstruction-critical region while
  the context probe retains ~0.609, beating the `probe="latest"` (TOVA) reference
  (~0.248); a flat control shows no advantage. Downstream perturbation reported
  as-is.
- The paper's numbers (3–4× reduction, ~2× decode, negligible loss up to 170K on
  LLaMA3.1/Qwen2.5/Gemma3) are the paper's, on trained models — not reproduced.

32 new tests (19 quantizer + 13 cache) and a deterministic offline benchmark
(`benchmark_scripts/benchmark_kvzip.py`).

### Changed — meta
- Replaced the dead Buy Me a Coffee handle with working **Ko-fi** and **Buy Me a
  Chai** links across the README, landing page, and `.github/FUNDING.yml`.
- Refreshed the JOSS paper (`paper/joss/paper.md`) to the current 37-method suite
  and the token-eviction family.

## [0.33.0] — 2026-07-10

### Added — MorphKV-adapted recent-window correlation retention (`method="morphkv"`)

The library's 36th method, joining the proxy-attention eviction family
(SnapKV, H2O, TOVA, PyramidKV, SqueezeAttention, ChunkKV, CaM, Keyformer). It
shares the H2O/TOVA scaffolding but introduces a **new ranking axis**: instead
of cumulative attention (H2O — inertial, early-token bias) or the single latest
query (TOVA — memoryless), it keeps a **constant-size** cache by ranking stored
tokens against the attention pattern of a **sliding window of recent tokens**,
so retention re-targets toward what the recent context actually reads. Inspired
by "Dialogue Without Limits: Constant-Sized KV Caches for Extended Responses in
LLMs" (Ghadia et al., **ICML 2025**, arXiv:2503.00979) — documented as
"MorphKV-adapted (VeloxQuant-MLX implementation)," not a faithful port.

- **`veloxquant_mlx/quantizers/morphkv.py`** — `MorphKVState`,
  `init_morphkv_state` (validates budget/window/sink bounds), `morphkv_update`
  (recent-window relevance ranking + protected sinks/recent-window eviction),
  `morphkv_get_kv`, `morphkv_fp16_bytes`, `full_morphkv_fp16_bytes`, and
  `_recent_relevance` (mean key-as-query proxy-attention over the recent window).
- **`veloxquant_mlx/cache/morphkv_cache.py`** — `MorphKVKVCache`, a
  single-layer, no-coordinator, no-`.bits`, fp16 cache with byte-accounting
  properties (`morphkv_kept_bytes`, `full_seq_bytes`, `compression_ratio`,
  `tokens_seen`, `tokens_kept`).
- **Config** (`cache/base.py`): `morphkv_budget` (512), `morphkv_n_sink` (4),
  `morphkv_window` (8; **1 = TOVA-adapted**).
- **32 tests** (19 quantizer + 13 cache) and a deterministic offline benchmark
  (`benchmark_scripts/benchmark_morphkv.py` + committed results JSON).

### Honest scope

- **`morphkv_window=1` collapses onto TOVA-adapted, bit-for-bit** — the single
  recent key's attention over the keep set is exactly TOVA's latest-token
  ranking; a test asserts the kept set equals TOVA's. **No H2O collapse is
  claimed** — MorphKV recomputes from the live window each step and never
  becomes H2O's cumulative-forever rule.
- **Constant-size, recomputed — not accumulated.** No cumulative score array is
  stored; retention is recomputed each step from the live keep set and the last
  `morphkv_window` keys.
- **Key-as-query proxy** (same as H2O/TOVA/Keyformer-adapted): the incoming key
  stands in for the unseen query.
- **Mechanism evidence is the recent-relevant retention rate.** Under a
  constructed topic shift, cumulative H2O scoring retains ~0% of the
  recent-relevant region (captured by stale early heavy hitters) while MorphKV
  re-targets toward it; the recent signal is made deliberately weak/noisy so a
  wider window materially beats the `window=1` (TOVA) reference. A "stable"
  control shows no advantage. Downstream probe perturbation is a noisier
  secondary effect, reported as-is. The paper's accuracy/memory numbers are the
  paper's, on trained models — not reproduced. No RoPE remapping; uniform
  budget/window across heads; offline-synthetic only (no model-level
  perplexity/throughput benchmark).

---

## [0.32.0] — 2026-07-10

### Added — Keyformer-adapted Gumbel-regularized heavy-hitter eviction (`method="keyformer"`)

The library's 35th method, joining the proxy-attention eviction family
(SnapKV, H2O, TOVA, PyramidKV, SqueezeAttention, ChunkKV, CaM). Structurally it
**is** H2O-adapted — additive key-as-query proxy-attention accumulation with a
protected-sink top-budget eviction — plus **one** new ingredient: **Gumbel
noise** on the eviction logits. The noise stops a "late riser" (a token that
reads low early, before the queries that attend to it arrive) from being
greedily pruned before it can recover. Inspired by "Keyformer: KV Cache
Reduction through Key Tokens Selection for Efficient Generative Inference"
(Adnan et al., **MLSys 2024**, arXiv:2403.09054) — documented as
"Keyformer-adapted (VeloxQuant-MLX implementation)," not a faithful port.

- **`veloxquant_mlx/quantizers/keyformer.py`** — `KeyformerState`,
  `init_keyformer_state` (validates `tau >= 0` and evictable room),
  `keyformer_update` (proxy-attention accumulation + `score + tau·gumbel`
  eviction ranking), `keyformer_get_kv`, `keyformer_fp16_bytes`,
  `full_keyformer_fp16_bytes`, and `_gumbel_at` (a deterministic Gumbel(0,1)
  draw keyed by `(seed, position)` via inverse-CDF).
- **`veloxquant_mlx/cache/keyformer_cache.py`** — `KeyformerKVCache`, a
  single-layer wrapper (no coordinator) modeled on `H2OKVCache`; per-head
  states seeded with a per-head offset so heads' frozen noise is independent.
- **`cache/base.py`** — `method="keyformer"`, config fields, factory branch.
- Config: `keyformer_budget` (512), `keyformer_n_sink` (4), `keyformer_recent`
  (0, extension), `keyformer_tau` (1.0; **0 = H2O-adapted**), `keyformer_seed`
  (0).
- **Tests (29):** `tests/quantizers/test_keyformer.py` (17) and
  `tests/cache/test_keyformer_cache.py` (12) — incl. the `tau=0`==H2O collapse,
  `tau=0` seed-invariance, Gumbel determinism, and the late-riser survival
  mechanism.
- **Benchmark:** `benchmark_scripts/benchmark_keyformer.py` +
  `keyformer_benchmark_results.json` (deterministic in all non-timing fields).

### Honest scope

- **`keyformer_tau=0` collapses onto H2O-adapted, bit-for-bit.** The only thing
  Keyformer adds over H2O is the Gumbel regularizer; a test asserts the `tau=0`
  kept set equals H2O's over an identical stream, and the benchmark prints an
  `h2o` cross-check column.
- **Frozen per-position Gumbel, not the paper's annealed schedule.** The paper
  redraws Gumbel noise and anneals a temperature across generation; a cache has
  no trustworthy global step, so we draw one deterministic Gumbel value per
  token position (seeded by `keyformer_seed` + a per-head running position) and
  freeze it. Preserves the "don't doom a borderline token on one low reading"
  intent; **not** claimed equivalent to the schedule.
- **Key-as-query proxy** (same as H2O/SnapKV-adapted): the incoming key stands
  in for the unseen query, not the model's real attention logits.
- **Mechanism evidence is the survival rate.** Under constructed late-riser
  geometry, greedy `tau=0` evicts the planted riser 100% of the time while
  `tau=6` rescues it ~75% of the time. The downstream probe-attention
  perturbation is a noisier, regime-dependent secondary effect, reported as-is
  rather than cherry-picked. No RoPE remapping after eviction. Uniform
  budget/tau across heads. No model-level perplexity/throughput benchmark —
  offline-synthetic survival-rate, output-perturbation and byte-accounting only.

---

## [0.31.0] — 2026-07-09

### Added — Q-Filters-adapted query-agnostic projection eviction (`method="qfilters"`)

The library's 34th method and its **fourth eviction scorer class** — after
attention/proxy (SnapKV, H2O, TOVA, PyramidKV, SqueezeAttention, ChunkKV,
CaM), structural (StreamingLLM, sink), and intrinsic-norm (L2Norm). Each
cached key is scored by its projection onto a single frozen per-head
direction (the *Q-Filter*); over budget, the highest-scoring tokens are kept,
with sinks and an optional recent window protected. Inspired by "Q-Filters:
Leveraging QK Geometry for Efficient KV Cache Compression" (arXiv:2503.02812,
**preprint**) — documented as "Q-Filters-adapted (VeloxQuant-MLX
implementation)," not a faithful port.

- `veloxquant_mlx/quantizers/qfilters.py` — `QFiltersState`,
  `estimate_filter_dir` (top singular vector of the observed keys, frozen
  after `qfilters_calib_tokens`), `qfilters_update`, `qfilters_get_kv`, byte
  helpers (K+V fp16 plus the float32 filter direction).
- `veloxquant_mlx/cache/qfilters_cache.py` — `QFiltersKVCache`, single-layer,
  no coordinator, modeled on `L2NormKVCache`.
- `veloxquant_mlx/cache/base.py` — `method="qfilters"` config fields
  (`qfilters_budget` 512, `qfilters_n_sink` 4, `qfilters_recent` 0,
  `qfilters_calib_tokens` 128, `qfilters_sign` 1), factory dispatch.
- 27 tests (12 quantizer + 15 cache), all passing.
- `benchmark_scripts/benchmark_qfilters.py` + committed
  `qfilters_benchmark_results.json` (deterministic; sign±1, best-of-sign,
  KNorm/H2O/random arms, two geometries, `filter_cosine` field).
- Docs: `docs-site/docs/algorithms/qfilters.md`, sidebar/overview entries,
  cross-links from `knorm.md` and `h2o.md`.

**Honest scope.**

- **The filter is key-SVD-derived, not query-SVD-derived.** The paper
  estimates the direction offline from a sample of *query* vectors; a
  cache-side library never sees queries, so we substitute the SVD of the
  first observed *keys*. This recovers the dominant *axis* but not which
  *end* is important — the sign a query would disambiguate. The committed
  benchmark shows the key-SVD recovering the planted axis
  (`filter_cosine ≈ 0.97`) while which raw sign arm wins flips row to row, so
  `qfilters_sign` is a **genuine ablation**. Nothing here is claimed
  equivalent to the paper's query-derived filter.
- **Path-dependent** (unlike L2Norm): prefill-in-one-block and
  token-by-token decode can freeze different filters and diverge — no
  prefill/decode bit-for-bit equivalence guarantee (deliberately not tested).
- Preprint, no venue. No RoPE remapping after eviction. Uniform budget across
  heads. `qfilters_recent` is an extension, off by default. No model-level
  perplexity/throughput benchmark — offline-synthetic output-perturbation and
  byte-accounting only.

---

## [0.30.1] — 2026-07-08

### Fixed — PyPI package metadata (no code changes)

Metadata-only patch release. PyPI mirrors such as pepy.tech showed no
summary/version/license/author for the package because the published
metadata was malformed in ways downstream consumers reject:

- **Summary** was a ~700-character 33-method list — replaced with a proper
  one-line summary (the full method list lives in the README, which is the
  PyPI long description).
- **License** field contained the entire MIT license text
  (`license = { file = "LICENSE" }` embeds the file verbatim) — now a PEP 639
  SPDX expression (`License-Expression: MIT`, `License-File: LICENSE`);
  the deprecated `License ::` classifier was dropped per PEP 639.
- **Author** was empty (name+email pairs emit only `Author-email:`) — now
  also emits `Author: Rajveer Rathod`.

Wheel/sdist contents are otherwise identical to 0.30.0.

## [0.30.0] — 2026-07-08

### Added — SKVQ: sliding-window reorder + clip quantization (`method="skvq"`)

Sliding-window quantization with two mechanisms new to the library, inspired
by "SKVQ: Sliding-window Key and Value Cache Quantization for Large Language
Models" (Duanmu, Yuan, Li, Duan, Zhang, Lin — **COLM 2024**,
arXiv:2405.06219). Documented as **"SKVQ-adapted (VeloxQuant-MLX
implementation)"** — not a faithful port.

- **Channel reordering** — per-head permutations sort head-dim channels by
  dynamic range so channels of similar range share a quantization group
  (one wide channel no longer stretches the scale for its whole group).
  Computed from the **first flushed chunk** of live traffic, then frozen.
- **Clipped dynamic quantization** — per-token, per-group asymmetric
  min/max quantization whose window is shrunk by a clip factor α found by
  **per-group grid search** against reconstruction MSE; α=1 (plain min/max)
  is always in the grid, so the search never loses under its own metric.
  The chosen α is folded into the stored (lo, scale) — nothing extra kept.
- **Sliding fp16 window + sink filter** — the NSNQuant chunk-flush idiom:
  tokens aging past `skvq_window` are quantized once and frozen; the first
  `skvq_n_sink` tokens stay fp16 (the paper's attention-sink filter). Both
  K and V quantized, per-token channel groups (reordering is what makes
  that viable for keys).
- **Path independence, pinned by test:** prefill-in-one-block and
  token-by-token decode produce **bit-for-bit identical caches**. Fully
  deterministic — no RNG anywhere.
- Code: `veloxquant_mlx/quantizers/skvq.py` (`channel_permutation`,
  `invert_permutation`, `apply_permutation`, `clipped_group_quant`,
  `clipped_group_dequant`, `skvq_round_trip`, byte helpers),
  `veloxquant_mlx/cache/skvq_cache.py` (`SKVQKVCache`), config fields
  `skvq_bits_key`/`skvq_bits_value` (2/2), `skvq_group_size` (32),
  `skvq_window` (128), `skvq_n_sink` (5), `skvq_reorder`,
  `skvq_clip_search`/`skvq_clip_alpha`, `skvq_max_ctx`. No coordinator —
  single-layer factory branch.
- Tests: 13 quantizer + 18 cache (31 new), incl. α=1 ≡ plain min/max
  against a numpy reference, never-worse clip search, frozen permutations,
  sink-row fp16 exactness, closed-form byte accounting, `for_model` wiring.
- Benchmark (`benchmark_scripts/benchmark_skvq.py`, committed
  `skvq_benchmark_results.json`, offline-synthetic): under a
  heterogeneous-channel regime, reordering cuts key MSE a further **16.9%**
  on top of clip search and collapses per-channel normalized error ~450×;
  clip search adds **14.0%** on top of reordering; under the homogeneous
  control reordering buys **−0.3%** (nothing) — both regimes reported. The
  repo's KIVI reference wins several heterogeneous rows outright (its
  per-channel key scheme is intrinsically immune to channel heterogeneity)
  — reported as measured.

### Honest scope
- The paper's offline calibration (KMeans channel clustering on WikiText-2,
  attention-output-MSE clip search, permutation fused into projection
  weights) is replaced by first-chunk statistics with an explicit runtime
  permute/inverse-permute — a documented adaptation, not the paper's
  pipeline.
- No 1.5-bit value packing, no FP8(E4M3) metadata (CUDA packing artifacts);
  integer bit-widths and fp16 metadata, all counted in byte accounting.
- That real transformer K/V exhibit the heterogeneous-channel regime is the
  paper's premise (shared with KIVI/KVQuant) — the offline-synthetic
  benchmark cannot validate it, and the homogeneous control shows
  reordering buys nothing without it.
- No model-level (perplexity/throughput) benchmark run.

## [0.29.0] — 2026-07-07

### Added — L2Norm: intrinsic key-norm eviction (`method="knorm"`)

- **`veloxquant_mlx.cache.knorm_cache.L2NormKVCache`** — the library's
  **thirty-second configuration** and its first **intrinsic-signal** eviction
  cache. *Inspired by, not a faithful port of,* "A Simple and Effective L2
  Norm-Based Strategy for KV Cache Compression" (Devoto, Zhao, Scardapane &
  Minervini, EMNLP 2024, arXiv:2406.11430). Every eviction method shipped so
  far scores tokens with attention / a key-as-query proxy (SnapKV, H2O,
  TOVA, PyramidKV, SqueezeAttention, ChunkKV, CaM) or pure structure
  (StreamingLLM, sink, sliding-window); L2Norm reads importance **directly
  off the stored key** — the paper's trained-LM finding is that *low* key
  norm predicts *high* attention, so the lowest-norm tokens are kept. Note
  the sign inversion vs ChunkKV's `key_norm` option and ZipCache's saliency
  proxy (which treat high norm as important) — the inversion is the paper's
  empirical content.
- **`veloxquant_mlx.quantizers.knorm`** — `KnormState`, `init_knorm_state`,
  `knorm_update` (vectorized: norms are computed once at insertion and never
  updated, so eviction is a single protected top-k per incoming block — no
  per-token softmax-over-cache loop like H2O), `knorm_get_kv`,
  `knorm_fp16_bytes`, `full_knorm_fp16_bytes`.
- **Two properties fall out of the intrinsic score** (both measured/pinned):
  - **Speed:** 0.3–1.2 ms per prefill block vs H2O-adapted's 37–275 ms on
    identical inputs in the committed harness (~100–800×).
  - **Path independence** (`knorm_recent=0`): the kept set equals the global
    budget-best over all tokens seen regardless of arrival grouping (the
    "keep k best with a heap" invariant) — prefill and token-by-token decode
    produce bit-for-bit identical caches, pinned by test at the primitive
    and wrapper level. No accumulating-score method has this property.
- **Config** — `knorm_budget` (default 512), `knorm_n_sink` (default 4),
  `knorm_recent` (default 0; extension, breaks path independence when on),
  `knorm_keep` (`"low"` paper default | `"high"` inverted ablation).
  Build-time validation (keep mode, sinks+recent < budget). No coordinator.
- **Tests** — 10 quantizer + 14 cache tests (903 total collected).
- **Benchmark** — `benchmark_scripts/benchmark_knorm.py` + committed
  `knorm_benchmark_results.json` (offline-synthetic): under geometry
  constructed to exhibit the paper's correlation, keep-low beats random
  eviction by **+0.17** mean output perturbation and the inverted scorer by
  **+0.21**, and beats H2O-adapted on most rows at matched budget; under
  the isotropic control the advantage **reverses** (keep-low ~0.07 worse
  than random), reported in full. **Explicitly NOT a model-level
  perplexity/throughput benchmark.**

### Honest scope

- The low-norm ⇒ high-attention correlation is the **paper's empirical
  claim about trained models**. Synthetic data cannot validate it — the
  benchmark validates the machinery under constructed geometry and shows
  the method underperforming random eviction when that geometry is absent.
- No RoPE position-ID remapping after eviction; uniform budget/n_sink
  across heads (same as the rest of the eviction family).
- `knorm_recent` and `knorm_keep="high"` are extensions beyond the paper,
  both off by default.
- No model-level benchmark run.

## [0.28.0] — 2026-07-06

### Added — NSNQuant: calibration-free universal-codebook VQ (`method="nsnquant"`)

- **`veloxquant_mlx.cache.nsnquant_cache.NSNQuantKVCache`** — the library's
  **thirty-first configuration** and its first **calibration-free
  distribution-matching VQ**. *Inspired by, not a faithful port of,*
  "NSNQuant: A Double Normalization Approach for Calibration-Free Low-Bit
  Vector Quantization of KV Cache" (Son, Choi & Yoo, NeurIPS 2025,
  arXiv:2505.18231). Every other VQ method in the repo either fits its
  codebook to the data (RVQ's per-sequence k-means, CommVQ) or uses a
  data-independent geometric code (RaBitQ signs, VecInfer binary, PolarQuant
  grids, QJL sketches); NSNQuant inverts the relationship — a
  **Normalize-Shift-Normalize transform + Hadamard rotation reshapes K/V
  tokens onto the standard normal distribution**, so one codebook built
  offline from synthetic Gaussian samples (never model activations)
  quantizes any model at 1–2 bits/element.
- **`veloxquant_mlx.quantizers.nsnquant`** — pure primitives: `nsn_transform`
  / `nsn_inverse` (token-norm → channel-mean shift → token-norm, exact
  restoration `x̂ = s1·(s2·x_nsn + o)`), `build_universal_codebook`
  (deterministic seeded spherical k-means on synthetic standard-normal
  samples; "magnitude" positive-orthant variant for 2-bit + sign mask,
  "signed" variant for 1-bit), `vq_encode`/`vq_decode` (8-dim subvector
  cosine matching, uint8 indices), `hadamard_forward`/`hadamard_inverse`
  (reusing `mx.hadamard_transform` — norm-preserving, so it composes with
  NSN's stored scales).
- **Chunk-flush residual buffer** — KIVI's fp16-residual idiom, upgraded:
  every `nsn_residual_length` tokens age past the quantized frontier as one
  self-contained chunk with its own online channel mean (no frozen
  statistics, no coordinator, chunk *i* forever independent of later
  arrivals). Prefill and decode produce identical quantized state by
  construction — verified bit-for-bit by test. Unlike KIVI's
  incoming-block-only simplification, decode tokens *do* get quantized once
  they age out.
- **Config** — `nsn_bits` (default 2: uint8 sign mask + uint8 codebook index
  per 8-dim subvector = 2 bits/element; 1: index only), `nsn_residual_length`
  (default 64; the paper recommends 128 for 1-bit), `nsn_codebook_size`
  (default 256), `nsn_subvector_dim` (default 8), `nsn_seed` (default 1234),
  `nsn_max_ctx` (default 8192). Both keys **and** values quantized (mirrors
  the paper; unlike the keys-only SVDq/xKV precedent). Build-time validation
  with clear messages (bits ∈ {1,2}, head_dim divisibility, Hadamard
  compatibility).
- **Byte accounting** — payload at exactly `nsn_bits` bits/element plus fp16
  metadata counted honestly (`s1`+`s2` per token, `o` per chunk ≈ 0.5
  bits/element at defaults — the paper double-quantizes these to ~0.23; we
  don't, and say so); `residual_fp16_bytes` reported separately as a
  snapshot so ratios aren't inflated. ~2.5 effective bits/element at 2-bit
  defaults → ~6.4× vs fp16.
- **Tests** — 16 quantizer + 19 cache tests (871 total passing), including a
  mechanism-validation ablation (on channel-biased input the full NSN
  pipeline must beat the identical Hadamard+VQ without NSN by a pinned
  margin) and the prefill-vs-decode path-independence check.
- **Benchmark** — `benchmark_scripts/benchmark_nsn.py` + committed
  `nsn_benchmark_results.json` (offline-synthetic, no model download):
  NSN gains **+0.038 (2-bit) / +0.110 (1-bit)** reconstruction cosine over
  the no-NSN ablation at strong synthetic channel bias, and the gain
  honestly **collapses to ~+0.001–0.002 when the input is already centered**
  (NSN only helps when there is a bias to remove); 0.96–0.98 cosine at ~2.5
  effective bits/element, above a KIVI-2bit baseline (0.66–0.88) on every
  row of the sweep. **Explicitly NOT a model-level perplexity/throughput
  benchmark.**

### Honest scope

- **Post-RoPE keys** — the paper applies NSN to keys *before* RoPE and defers
  RoPE onto the stored mean inside a custom attention kernel; our cache
  wrappers receive post-RoPE keys from `update_and_fetch`, so NSN + Hadamard
  run post-RoPE. This is the central simplification of the adaptation.
- **No value-projection Hadamard fusion** (model surgery) — the value-side
  Hadamard is applied explicitly to cached tensors instead.
- **No gradient fine-tuning of the codebook** — seeded spherical k-means
  only; expect a slightly worse codebook than the paper's.
- **No 4-bit double quantization of metadata** — fp16, counted.
- **No fused kernels** — MLX ops; on Apple Silicon the win is memory, not
  throughput, exactly as with KIVI.
- **No model-level benchmark run** — offline-synthetic reconstruction and
  byte-accounting numbers only.

## [0.27.0] — 2026-07-06

### Added — xKV: cross-layer shared-subspace key compression (`method="xkv"`)

- **`veloxquant_mlx.cache.xkv_cache.XKVCache`** — the library's **thirtieth
  configuration** and the **third cross-layer** mechanism, alongside XQuant
  (code reuse) and MiniCache (SLERP direction merge). *Inspired by, not a
  faithful port of,* "xKV: Cross-Layer KV-Cache Compression via Aligned
  Singular Vector Extraction" (Chang, Lin, Lin, Chiang, Akhauri, Dai, Jiang,
  Li, Ceze, Wu & Abdelfattah, arXiv:2503.18893, preprint). Every other
  cross-layer method either reuses one anchor's codes (XQuant) or merges a
  *pair* of layers' directions (MiniCache); xKV instead **jointly factorizes
  a whole group of layers** into one shared low-rank SVD basis, amortizing
  the basis storage cost across every member of the group.
- **`veloxquant_mlx.cache.xkv_coordinator.XKVCoordinator`** — a
  fan-in-then-fan-out coordinator: every group member publishes its own raw
  prefill keys; once all members of a group have published for the same
  token range, the joint SVD runs once and the resulting shared basis is
  broadcast back to every member (including whichever one triggered the
  computation). This is a different coordination shape than XQuant/MiniCache,
  which have a single publisher and one or more readers.
- **`veloxquant_mlx.quantizers.xkv`** — pure primitives: `pair_layers_grouped`
  (fixed-size contiguous grouping, including a trailing partial group),
  `joint_svd_compress` (stack N layers' centered keys, single truncated SVD),
  `project_into_shared_basis`, `reconstruct_from_shared_basis`,
  `quantize_latents_uniform`.
- **Grouping** — `xkv_group_size` (default 2) chunks attention-bearing layers
  into fixed contiguous groups; layer 0 of each group is the conventional
  "leader" (the only member reporting the amortized `shared_basis_bytes`
  cost, avoiding double-counting when bytes are summed across layers).
- **Config** — `xkv_group_size` (default 2), `xkv_rank` (default `None` →
  energy-threshold selection), `xkv_energy_threshold` (default 0.95),
  `xkv_latent_bits` (default 4 — single-bit-width latent quantization, not
  SVDq-style mixed-bit routing), `xkv_group_quant_size` (default 32),
  `xkv_max_ctx` (default 8192). Keys only — values pass through fp16
  unchanged, mirroring SVDq's existing precedent in this repo.
- **Tests** — 9 quantizer tests + 14 cache tests (all passing), including a
  group-of-1 degeneracy check (`joint_svd_compress` on a single matrix
  matches SVDq's plain single-layer SVD at the same rank) and a
  mechanism-validation test (a shared basis fit jointly across synthetic
  layers with genuinely shared low-rank structure reconstructs better than
  independent per-layer SVD on unrelated noise at matched rank).
- **Benchmark** — `benchmark_scripts/benchmark_xkv.py` + committed
  `xkv_benchmark_results.json` (offline-synthetic). Sweeps group size (2–4)
  and a synthetic shared-structure fraction against an independent-per-layer
  -SVD baseline at matched rank: reconstruction MSE lands within ~1% of
  independent SVD across every configuration tested (near-parity, not a
  quality regression), while byte cost is **8–20% lower** than independent
  SVD, improving with larger group sizes — the amortization win the
  shared-basis mechanism is designed to deliver.

### Honest scope

- Fixed contiguous layer grouping — no CKA-based (Centered Kernel Alignment)
  validation that the grouped layers actually share a subspace, unlike the
  paper's empirical per-architecture grouping.
- No "Selective Reconstruction" — the paper's decode-time latency
  optimization (exactly reconstruct a subset of group layers, derive the
  rest) is not implemented; every layer is fully reconstructed on every
  fetch, like every other wrapper in this repo.
- Single-bit-width latent quantization, not SVDq's importance-ranked
  mixed-bit routing — xKV's distinguishing feature is the shared basis, not a
  novel bit-allocation scheme.
- **No model-level (perplexity/throughput) benchmark run.** The harness
  measures reconstruction-MSE parity and byte-accounting savings against an
  independent-SVD baseline, and an output-perturbation proxy — not end-to-end
  task quality on a real model.
- Docs: new `docs-site/docs/algorithms/xkv.md`, sidebar + overview + intro +
  changelog entries, cross-links from XQuant and MiniCache pages. README/
  landing counts: twenty-nine → thirty strategies; version bump 0.26.0 →
  0.27.0.

## [0.26.0] — 2026-07-04

### Added — CaM: cache merging (merge evicted tokens instead of dropping) (`method="cam"`)

- **`veloxquant_mlx.cache.cam_cache.CaMKVCache`** — the library's **eighth
  eviction configuration** and the first on the **merge-vs-drop** axis. *Inspired
  by, not a faithful port of,* "CaM: Cache Merging for Memory-efficient LLMs
  Inference" (Zhang, Du, Luo, Zhong, Zhang, Liu & Ji, ICML 2024, PMLR
  235:58840-58850). Every other eviction method permanently discards the tokens it
  evicts; CaM instead **merges** each evicted token into the surviving token it
  most resembles (a cosine-weighted blend of the value rows, and optionally the
  keys), then removes only the redundant slot. The eviction *choice* is H2O's;
  only the disposition differs. With `cam_merge="drop"` it reduces **bit-for-bit**
  to H2O-adapted.
- **`veloxquant_mlx.quantizers.cam`** — pure primitives: `most_similar_survivor`
  (nearest retained non-sink key by cosine), `merge_pair` (the weighted blend),
  `CaMState` + `init_cam_state` / `cam_update` / `cam_get_kv` / `cam_fp16_bytes` /
  `full_cam_fp16_bytes`.
- **Merge modes** — `cam_merge="sim_weighted"` (default) blends by
  `w = clip(cos(k_evicted, k_survivor), 0, 1)`; `"mean"` is an unweighted average;
  `"drop"` skips the blend (== H2O). Values are always merged; keys only when
  `cam_merge_keys=True`.
- **Config** — `cam_budget` (default 512), `cam_n_sink` (default 4), `cam_merge`
  (default `"sim_weighted"`), `cam_merge_keys` (default False). No coordinator;
  the default `KVCacheBuilder.for_model()` path returns one `CaMKVCache` per layer.
- **Tests** — 18 quantizer tests + 14 cache tests (all passing), including a
  bit-for-bit `cam_merge="drop"` == H2O equivalence (identical kept keys *and*
  values vs `H2OKVCache`) at both the primitive and cache level.
- **Benchmark** — `benchmark_scripts/benchmark_cam.py` + committed
  `cam_benchmark_results.json` (offline-synthetic, Apple Silicon). Measures output
  **perturbation** (cosine distance of the compressed-cache attention output vs the
  full cache over probe queries) against the H2O `drop` baseline; `sim_weighted`
  merging reduces perturbation and the gain grows with compression ratio
  (0.955 → 0.708 at `seq=1024, budget=64`, 16×), shrinking to ~0 at low compression.

### Honest scope

- Cosine-similarity merge weight rather than the paper's attention-prominence
  weight (which is ~0 for a just-appended token that overflows before it
  accumulates mass — the common streaming case); single nearest-survivor merge (no
  multi-target soft assignment / sampling); key-as-query proxy; no RoPE remapping;
  uniform budget across heads.
- **No model-level (perplexity/throughput) benchmark run.** The harness measures
  the output-perturbation proxy CaM targets, not end-to-end task quality.
- Docs: new `docs-site/docs/algorithms/cam.md`, sidebar + overview + intro +
  changelog entries, cross-links from H2O and ChunkKV. README/landing counts:
  twenty-eight → twenty-nine strategies; version bump 0.25.0 → 0.26.0.

## [0.25.0] — 2026-07-04

### Added — ChunkKV: chunk-level (semantic-block) eviction (`method="chunkkv"`)

- **`veloxquant_mlx.cache.chunkkv_cache.ChunkKVCache`** — the library's **seventh
  eviction configuration** and the first to evict at **chunk** rather than **token**
  granularity. *Inspired by, not a faithful port of,* "ChunkKV: Semantic-Preserving
  KV Cache Compression for Efficient Long-Context LLM Inference" (Liu et al., 2025,
  arXiv:2502.00299). Every other eviction method scores and drops individual tokens;
  ChunkKV partitions the sequence into contiguous chunks of `chunk_size` tokens and
  keeps or drops each chunk *as a whole*, preserving local coherence that token-level
  eviction shreds. When `chunk_size=1` it reduces **bit-for-bit** to H2O-adapted.
- **`veloxquant_mlx.quantizers.chunkkv`** — pure primitives: `chunk_partition`
  (split into sink + body chunks), `chunk_scores` (mean-pool a per-token score into
  per-chunk scores), `chunkkv_keep_mask` (chunk-aligned keep-mask for a budget),
  `ChunkKVState` + `init_chunkkv_state` / `chunkkv_update` / `chunkkv_trim_to` /
  `chunkkv_get_kv` / `chunkkv_fp16_bytes` / `full_chunkkv_fp16_bytes`.
- **Chunk-importance proxy** — `chunkkv_score="attn_mass"` (default) mean-pools H2O's
  cumulative attention mass; `chunkkv_score="key_norm"` mean-pools the key L2 norm
  (calibration-free, coarser). Sinks (`chunkkv_n_sink`) are always kept and never
  grouped into an evictable chunk.
- **Config** — `chunkkv_budget` (default 512), `chunkkv_chunk_size` (default 8),
  `chunkkv_n_sink` (default 4), `chunkkv_score` (`"attn_mass"` | `"key_norm"`).
  No coordinator: each layer resolves its own chunks, so the default
  `KVCacheBuilder.for_model()` path returns one `ChunkKVCache` per layer. Whole-chunk
  retention lets heads settle at slightly different counts, so the wrapper trims every
  head to the common minimum (`chunkkv_trim_to`) to emit a rectangular tensor.
- **Tests** — 19 quantizer tests + 14 cache tests (all passing), including a
  bit-for-bit `chunk_size=1` == H2O equivalence (identical kept keys *and* values vs
  `H2OKVCache`) at both the primitive and cache level. Survivors verified to be whole
  chunks; sinks always preserved; both score modes exercised; deterministic.
- **Benchmark** — `benchmark_scripts/benchmark_chunkkv.py` + committed
  `chunkkv_benchmark_results.json` (offline-synthetic, Apple Silicon). Confirms
  `chunk_size=1` reproduces H2O and that larger chunks cut the pure-Python eviction
  pass sharply (~12.7× fewer/faster passes at `C=16` vs `C=1` on the
  `seq=1024, budget=128` shape) while holding compression.

### Honest scope

- Mean-pooled per-token score as a proxy for the paper's attention-over-chunk
  importance; no layer-wise kept-index reuse (each layer resolves chunks independently).
- Key-as-query proxy for the `attn_mass` scorer (same as H2O-adapted); no RoPE
  position-ID remapping after eviction; uniform budget across heads within a layer.
- **No model-level (perplexity/throughput) benchmark run.** The harness measures
  compression, kept-token count, and eviction latency on synthetic data. ChunkKV's
  semantic-coherence advantage is a real-attention property and is not claimed from
  the synthetic harness.
- Docs: new `docs-site/docs/algorithms/chunkkv.md`, sidebar + overview + changelog
  entries, cross-links from SnapKV and SqueezeAttention. README intro now reads
  "twenty-eight compression strategies" (seven token-eviction caches). Landing page
  updated with a ChunkKV card, picker entry, quickstart tab, and what's-new item.

## [0.24.1] — 2026-07-04

### Changed — documentation & landing page

- **README** — dynamic shields.io PyPI version badge (auto-reads the live release),
  new pepy.tech total-downloads badge, tests updated to 750/756, changelog badge to
  0.24.1, and the intro now reads "twenty-seven compression strategies" (six of them
  token-eviction caches). No code or API changes.
- **Landing page** — "Method Library" redesign: uniform card grid grouped by category
  (Eviction / Quantization / Low-rank / Cross-layer), quiet version metadata, a single
  NEW pill on the three latest methods, and progressive-disclosure `<details>`
  expanders. De-duplicated the install/quickstart sections and added a SqueezeAttention
  quickstart tab. Fixed an invisible footer tagline and stale test/version counts.

## [0.24.0] — 2026-07-03

### Added — SqueezeAttention: 2D layer×token data-driven budget eviction (`method="squeeze"`)

- **`veloxquant_mlx.cache.squeeze_cache.SqueezeAttentionCache`** — the library's
  first **2D (layer × token)** budget eviction method and the first with a
  **data-driven** per-layer budget. *Inspired by, not a faithful port of,*
  "SqueezeAttention: 2D Management of KV-Cache in LLM Inference via Layer-wise
  Optimal Budget" (Wang et al., 2024, arXiv:2404.04793). SqueezeAttention is
  H2O's cumulative-attention-mass eviction with a per-layer budget that is
  *measured*, not assumed: each layer reports its attention **concentration**
  during prefill and a fixed total budget is reallocated toward broad
  (low-concentration) layers and away from concentrated ones. When
  `squeeze_strength=0.0` it reduces exactly to uniform H2O.
- **`concentration_score(keys)`** — an attention-free concentration proxy: mean
  pairwise cosine similarity of a layer's key set. High → keys cluster →
  attention concentrated → the layer needs *less* budget.
- **The allocator — `squeeze_budgets(concentrations, avg_budget, n_sink, strength)`** —
  reallocates a fixed total by inverse-concentration (mean held ≈ `avg_budget`,
  floored at `n_sink + 1`); `strength` interpolates linearly between uniform
  (`0.0`) and the full split (`1.0`).
- **`SqueezeCoordinator`** — the first eviction method with a **runtime
  re-budgeting** step. A single shared coordinator (injected at
  `KVCacheBuilder.for_model()` build time) collects per-layer concentration
  during prefill, computes the schedule **once at the prefill boundary**, and
  publishes each layer's resolved budget; over-budget layers are then trimmed by
  H2O score. Unlike XQuant / MiniCache it exchanges only per-layer scalars and
  runs its allocation exactly once — decode steps use the frozen schedule.
- **Sixth distinct eviction configuration in VeloxQuant-MLX** — completing the
  budget-axis matrix: SnapKV (prefill-only), StreamingLLM (positional), H2O
  (uniform), TOVA (memoryless), PyramidKV (fixed per-layer pyramid),
  SqueezeAttention (data-driven per-layer budget).
- **Registered** as `method="squeeze"` in `KVCacheFactory`; new config fields
  `squeeze_budget` (avg, default 512), `squeeze_n_sink` (4), `squeeze_strength`
  (1.0), `squeeze_resolved_budget` (override, None).
- **28 quantizer + 19 cache tests — all 47 passing.** A synthetic benchmark
  (`benchmark_scripts/benchmark_squeeze.py`) sweeps
  `(n_layers, seq_len, avg_budget, strength)` and was run on Apple Silicon;
  results committed in `squeeze_benchmark_results.json`. Confirms the design:
  `strength=0.0` gives uniform budgets (== H2O); `strength>0` reallocates so the
  broad early layer keeps more than the concentrated deep layer; schedule mean
  ≈ `avg_budget`.

#### Adaptation limitations (documented, not a faithful port)

- Key-as-query proxy for both concentration measurement and within-layer
  eviction (same as H2O-adapted / PyramidKV-adapted).
- Cosine-dispersion proxy for attention entropy (paper reads actual attention
  maps, not visible at cache level).
- One-shot re-budget at the prefill boundary, frozen for decode.
- No RoPE position-ID remapping; uniform budget across heads within a layer.
- Benchmark is synthetic (schedule / kept-token / compression only); no
  model-level perplexity or throughput figure is claimed.

## [0.23.1] — 2026-07-03

### Changed

- **License** — extended the copyright notice to `2025-2026` to reflect ongoing
  active development. No code or API changes; this is a metadata-only release so
  the corrected copyright year is rendered on the PyPI project page.

## [0.23.0] — 2026-07-02

### Added — PyramidKV: layer-adaptive budget attention-mass eviction (`method="pyramidkv"`)

- **`veloxquant_mlx.cache.pyramidkv_cache.PyramidKVCache`** — the library's first
  **layer-adaptive budget** eviction method. *Inspired by, not a faithful port of,*
  "PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling"
  (Cai et al., 2024, arXiv:2406.02069). PyramidKV is H2O's cumulative-attention-mass
  eviction with a **per-layer budget** instead of a single global one: early layers
  (broad attention) get a large budget, deep layers (concentrated attention) get a
  small one, holding the *average* budget fixed so total memory matches a uniform
  baseline. When the pyramid is flat (`pyramid_beta=1.0`) it reduces exactly to
  H2O-adapted.
- **The allocator — `pyramid_budgets(n_layers, avg_budget, n_sink, beta)`** — returns
  the per-layer budget schedule (monotonically decreasing, mean ≈ `avg_budget`,
  floored at `n_sink + 1`). Resolved once at `KVCacheBuilder.for_model()` build time
  and baked into each layer's config as `pyramid_resolved_budget`. **No runtime
  coordinator** is needed (unlike XQuant / MiniCache) — layers never exchange data
  during generation; the only cross-layer signal is each layer's index, consumed at
  build time.
- **Fifth distinct eviction configuration in VeloxQuant-MLX:**
  - SnapKV-adapted — score-based, once at prefill end.
  - StreamingLLM-adapted — positional (recency + sink), constant-memory.
  - H2O-adapted — cumulative attention mass, **uniform** budget, every step.
  - TOVA-adapted — current-step attention weight (memoryless), every step.
  - PyramidKV-adapted — H2O scoring with a **per-layer pyramid** budget.
- **Adaptation limitations (documented, not hidden):**
  - Key-as-query proxy (same as H2O-adapted / SnapKV-adapted).
  - Fixed monotone (linear) budget schedule rather than the paper's
    prefill-entropy-derived allocation — funneling shape preserved, exact per-layer
    values not data-driven.
  - No RoPE position-ID remapping after eviction.
  - Uniform budget across heads within a layer (the pyramid is across layers).
- Primitives in `veloxquant_mlx/quantizers/pyramidkv.py`: `pyramid_budgets`,
  `PyramidState`, `init_pyramid_state`, `pyramid_update`, `pyramid_get_kv`,
  `pyramid_fp16_bytes`, `full_pyramid_fp16_bytes`.
- Config: `pyramid_budget` (int, default 512, the average/fallback), `pyramid_n_sink`
  (int, default 4), `pyramid_beta` (float, default 2.0 — pyramid steepness; 1.0 = flat).
  Single-cache `KVCacheFactory.create` (no layer context) falls back to
  `pyramid_budget` and behaves as one uniform-budget H2O layer.
- **Tests** — `tests/quantizers/test_pyramidkv.py` (24 tests) +
  `tests/cache/test_pyramidkv_cache.py` (19 tests): allocator shape/monotonicity/
  mean-preservation/flat==uniform/sink-floor/edge-cases, budget enforcement, sink
  protection, byte accounting, determinism, and `for_model` producing a decreasing
  pyramid of per-layer budgets (early layers keep more tokens than deep layers).
- Offline-synthetic harness in `benchmark_scripts/benchmark_pyramidkv.py` sweeping
  `(n_layers, seq_len, avg_budget, beta)` on synthetic fp16 data — **run on Apple
  Silicon**; results committed in `benchmark_scripts/pyramidkv_benchmark_results.json`
  (24 configs). They confirm the design end-to-end: `beta=1.0` gives a flat schedule
  (== uniform H2O), `beta>1.0` gives strictly decreasing budgets with early layers
  retaining more tokens than deep layers, and schedule mean == `avg_budget`
  everywhere. No model-level perplexity/throughput figures are claimed.

---

## [0.22.0] — 2026-07-01

### Added — TOVA: current-step attention-weight eviction, memoryless (`method="tova"`)

- **`veloxquant_mlx.cache.tova_cache.TOVAKVCache`** — the library's first
  **memoryless** eviction method. *Inspired by, not a faithful port of,*
  "Transformers are Multi-State RNNs" (Oren et al., 2024, arXiv:2401.06104), whose
  TOVA (Token Omission Via Attention) policy keeps a fixed-size cache by dropping,
  at each step, the single token receiving the **lowest attention weight in the
  current step**. On every step (prefill and decode alike), the approximate
  current-step attention distribution over the post-append cache is computed using
  the **new key vector as a proxy query** (true queries are not visible at
  cache-wrapper level — same approximation as SnapKV-adapted and H2O-adapted).
  When the cache exceeds `tova_budget`, the **lowest current-step-weight non-sink
  token** is permanently evicted. The cache is bounded at all times to
  `tova_budget` positions.
- **Fourth distinct eviction axis in VeloxQuant-MLX — and the key contrast with H2O:**
  - SnapKV-adapted — score-based, fires once at prefill end; grows during decode.
  - StreamingLLM-adapted — positional (recency + sinks), constant-memory throughout.
  - H2O-adapted — **cumulative** attention mass (inertial: past heavy hitters resist eviction).
  - TOVA-adapted — **current-step** attention weight (memoryless: a token that stops
    being attended to is evicted even if it dominated earlier). TOVA is the more
    reactive policy; H2O is the more conservative one.
- **Adaptation limitations (documented, not hidden):**
  - Key-as-query proxy: approximates the paper's true query attention signal.
  - No RoPE position-ID remapping after eviction.
  - Uniform `tova_budget` and `tova_n_sink` across all heads.
- Primitives in `veloxquant_mlx/quantizers/tova.py`: `TovaState`,
  `init_tova_state`, `tova_update`, `tova_get_kv`, `tova_fp16_bytes`,
  `full_tova_fp16_bytes`. No `scores` field — state carries no cross-step history.
- Config: `tova_budget` (int, default 512), `tova_n_sink` (int, default 4).
  Single-layer (no coordinator); `KVCacheBuilder.for_model()` propagates all
  `tova_*` fields via `dataclasses.replace`.
- **Tests** — `tests/quantizers/test_tova.py` (19 tests) +
  `tests/cache/test_tova_cache.py` (15 tests): init state, no-scores-field assertion,
  single-token bootstrap, multi-token absorption, budget enforcement (never exceeded
  across 30 decode steps), sink protection (sinks always present after evictions),
  n_sink=0 edge case, memorylessness (no scores carried across steps), current-step
  eviction correctness (a token orthogonal to the current key is dropped over a
  similar one), byte accounting formula, compression_ratio, tokens_seen, factory
  dispatch, for_model propagation, determinism.
- Offline-synthetic harness in `benchmark_scripts/benchmark_tova.py` sweeping
  `(seq_len, budget, n_sink)` on synthetic fp16 data — **run on Apple Silicon**;
  results committed in `benchmark_scripts/tova_benchmark_results.json` (28 configs).
  Measured compression ratio equals `seq_len / budget` exactly across every config
  (e.g. 2048 tokens at budget 64 → 32×). No model-level perplexity/throughput
  figures are claimed.

---

## [0.21.0] — 2026-07-01

### Added — H2O: cumulative attention-mass heavy-hitter oracle eviction (`method="h2o"`)

- **`veloxquant_mlx.cache.h2o_cache.H2OKVCache`** — the library's first
  **continuous-decode cumulative-score eviction** method. *Inspired by, not a
  faithful port of,* "H2O: Heavy-Hitter Oracle for Efficient Generative Inference
  of Large Language Models" (Zhang et al., ICLR 2024, arXiv:2306.14048). On every
  step (prefill and decode alike), each incoming token's approximate attention
  distribution over the existing cache is computed using the **new key vector as a
  proxy query** (true queries are not visible at cache-wrapper level — same
  approximation as SnapKV-adapted). The resulting softmax weights are accumulated
  into a per-token cumulative importance score. When the cache exceeds
  `h2o_budget`, the **lowest-score non-sink token** is permanently evicted.
  The cache is thus bounded at all times to `h2o_budget` positions.
- **Third distinct eviction axis in VeloxQuant-MLX:**
  - SnapKV-adapted — score-based, fires once at prefill end; grows during decode.
  - StreamingLLM-adapted — positional (recency + sinks), constant-memory throughout.
  - H2O-adapted — cumulative attention mass, budget-bounded at every step.
- **Adaptation limitations (documented, not hidden):**
  - Key-as-query proxy: approximates the paper's true query attention signal.
  - No RoPE position-ID remapping after eviction.
  - Uniform `h2o_budget` and `h2o_n_sink` across all heads.
  - Scores accumulate as a running sum of softmax weights; some paper variants
    accumulate unnormalised logits — may diverge at very low budgets.
- Primitives in `veloxquant_mlx/quantizers/h2o.py`: `H2OState`,
  `init_h2o_state`, `h2o_update`, `h2o_get_kv`, `h2o_fp16_bytes`,
  `full_h2o_fp16_bytes`.
- Config: `h2o_budget` (int, default 512), `h2o_n_sink` (int, default 4).
  Single-layer (no coordinator); `KVCacheBuilder.for_model()` propagates all
  `h2o_*` fields via `dataclasses.replace`.
- **Tests** — `tests/quantizers/test_h2o.py` (18 tests) +
  `tests/cache/test_h2o_cache.py` (15 tests): init state, single-token bootstrap,
  multi-token absorption, budget enforcement (never exceeded across 30 decode steps),
  sink protection (sinks always present after evictions), n_sink=0 edge case,
  score non-negativity, score accumulation across steps, byte accounting formula,
  compression_ratio, tokens_seen, factory dispatch, for_model propagation,
  determinism.
- Offline-synthetic harness in `benchmark_scripts/benchmark_h2o.py` sweeping
  `(seq_len, budget, n_sink)` on synthetic fp16 data. Not yet run on Apple Silicon
  hardware.

---

## [0.20.0] — 2026-07-01

### Added — StreamingLLM: sink + recency-window structural eviction (`method="streaming_llm"`)

- **`veloxquant_mlx.cache.streaming_llm_cache.StreamingLLMKVCache`** — the repo's
  first **constant-memory** cache and first **structural positional eviction** method.
  *Inspired by, not a faithful port of,* "Efficient Streaming Language Models with
  Attention Sinks" (Xiao et al., ICLR 2024, arXiv:2309.17453). Keeps only the first
  `stream_n_sink` token positions (frozen as attention sinks) and the most recent
  `stream_window_size` positions (rolling FIFO). All other positions are permanently
  evicted. Both prefill (`S > 1`) and decode (`S == 1`) tokens are processed
  identically through the same sink+window logic — the cache **never** grows beyond
  `stream_n_sink + stream_window_size` positions regardless of how many tokens are
  generated. The `streaming_ratio` and `tokens_in_window` properties report storage
  accounting.
- **Orthogonal to SnapKV-adapted**: SnapKV evicts by importance score at prefill and
  then grows during decode; StreamingLLM-adapted evicts continuously by position and
  stays constant-memory throughout generation.
- **Adaptation limitations (documented, not hidden):**
  - No attention mask adjustment — the model attends to all returned K/V positions; only
    the number of K/V rows is bounded.
  - No RoPE position-ID remapping — original token positions preserved in returned rows;
    remapping requires model-level patching.
  - Fixed `stream_n_sink` count — not adaptive.
- Primitives in `veloxquant_mlx/quantizers/streaming_llm.py`: `StreamingWindow`,
  `init_streaming_window`, `stream_update`, `stream_get_kv`, `stream_fp16_bytes`,
  `full_stream_fp16_bytes`.
- Config: `stream_n_sink` (int, default 4), `stream_window_size` (int, default 512).
  Single-layer (no coordinator); `KVCacheBuilder.for_model()` propagates all `stream_*`
  fields via `dataclasses.replace`.
- **Tests** — `tests/quantizers/test_streaming_llm.py` (17 tests) +
  `tests/cache/test_streaming_llm_cache.py` (15 tests): init shapes, sink absorption,
  FIFO trimming, constant-memory guarantee (30-step stress), stream_get_kv shape/dtype/
  sink-first ordering, byte accounting, streaming_ratio, large-prefill trim, n_sink=0
  edge, determinism, for_model config propagation. **32/32 passing.**
- Offline-synthetic harness in `benchmark_scripts/benchmark_streaming_llm.py` sweeping
  `(seq_len, window_size)` on synthetic data. Not yet run on Apple Silicon hardware.

---

## [0.19.0] — 2026-07-01

### Added — SnapKV: prefill observation-window token eviction (`method="snapkv"`)

- **`veloxquant_mlx.cache.snapkv_cache.SnapKVKVCache`** — the repo's first
  **token eviction** cache and the first where the paper's actual attention
  signal is computable at cache level without model surgery. *Inspired by, not
  a faithful port of,* "SnapKV: LLM Knows What You are Looking for Before
  Generation" (Yuan et al., ICLR 2025, arXiv:2404.14469). During prefill
  (`S > 1`), the last `snap_obs_window` key rows act as proxy queries; scaled
  dot-product softmax over all `S` prefix key positions gives per-token
  importance scores. The top-`snap_budget` tokens (plus `snap_n_sink`
  always-kept sink positions) are retained as fp16. All evicted positions are
  permanently dropped. Decode tokens (`S == 1`) are always appended — never
  evicted. The `eviction_ratio` and `keep_rate` properties report the storage
  accounting.
- **Adaptation:** the paper uses the final prompt *query* vectors for the
  observation window (not visible to a cache wrapper). We substitute the last
  `snap_obs_window` *key* vectors as proxy queries — stronger than key-norm
  alone (computes the actual attention distribution from K) but still an
  approximation. No max-pool smoothing (paper's `kernel_size > 1`). Uniform
  budget across all heads. Documented as "SnapKV-adapted (key-as-query proxy)"
  throughout; never claimed as a faithful port.
- Primitives in `veloxquant_mlx/quantizers/snapkv.py`: `obs_window_attention_scores`,
  `snap_select_indices`, `snapkv_compress`, `snapkv_fp16_bytes`, `full_fp16_bytes`
  (+ `SnapKVState`).
- Config: `snap_budget` (int, default 512), `snap_obs_window` (int, default 32),
  `snap_n_sink` (int, default 4). Single-layer (no coordinator); `KVCacheBuilder.for_model()`
  propagates all `snap_*` fields via `dataclasses.replace`.
- **Tests** — `tests/quantizers/test_snapkv.py` (18 tests) +
  `tests/cache/test_snapkv_cache.py` (13 tests): obs-window scores shape, dtype,
  value range; `obs_window` clamp; `snap_select_indices` exact count, sorted order,
  sink guarantee, high-score preference; `snapkv_compress` output shape/dtype;
  budget≥S no-eviction edge case; byte accounting; eviction ratio > 1; keep rate
  in range; decode accumulation; decode-only no-eviction; determinism;
  `for_model` propagation.
- **Benchmark** — `benchmark_scripts/benchmark_snapkv.py` (offline-synthetic,
  loads no model). **Not yet run** on hardware for committed numbers.
- **Honest scope:** key-as-query proxy; no max-pool smoothing; no per-head budget;
  no model-level benchmark yet.

## [0.18.0] — 2026-06-30

### Added — ZipCache: saliency-adaptive per-token mixed-precision (`method="zipcache"`)

- **`veloxquant_mlx.cache.zipcache_cache.ZipCacheKVCache`** — the repo's first
  **per-token mixed bit-width** cache. *Inspired by, not a faithful port of,*
  "ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token
  Identification" (He et al., NeurIPS 2024, arXiv:2405.14256). The top
  `zipcache_hi_fraction` of tokens by key L2-norm are quantized at `zipcache_hi_bits`;
  the rest at `zipcache_lo_bits`. Both groups remain quantized — this is not fp16
  protection (KIVI-Sink) nor head budgeting (AdaKV-proxy). Effective average key rate:
  `hi_frac × hi_bits + (1-hi_frac) × lo_bits`.
- **Adaptation:** the paper's true saliency signal is normalized attention scores,
  which are not observable by a cache wrapper. Key L2-norm is the proxy (same signal
  used by KIVI-Sink and AdaKV-proxy, but with a different decision — bit-width routing
  rather than fp16 protection or head budgeting). This is the third use of the key-norm
  proxy; the proxy weakness is documented plainly.
- Primitives in `veloxquant_mlx/quantizers/zipcache.py`: `token_key_norms`,
  `saliency_mask`, `channel_quant`, `channel_dequant`, `zipcache_compress`,
  `zipcache_reconstruct`, `zipcache_bytes`, `base_only_bytes`, `zipcache_quant_dequant`
  (+ `ZipCacheState`).
- Config: `zipcache_hi_bits`, `zipcache_lo_bits`, `zipcache_hi_fraction`,
  `zipcache_group_size`, `zipcache_quantize_values`. Single-layer (no coordinator);
  `KVCacheBuilder.for_model()` propagates all `zipcache_*` fields automatically via
  `dataclasses.replace`.
- **Tests** — `tests/quantizers/test_zipcache.py` (16 tests) +
  `tests/cache/test_zipcache_cache.py` (11 tests): saliency mask selects exact
  top-fraction by key-norm; 4-bit channel quant cosine > 0.995; 2-bit cosine > 0.8;
  compress/reconstruct shape and dtype; `hi_fraction=0` and `=1` edge cases;
  byte ordering `compressed ≤ fp16`, mixed-bit ≥ all-lo-bit baseline; effective avg
  bits in `[lo_bits, hi_bits]`; values-off passthrough; decode accumulation;
  determinism; build via both `create` and `for_model`.
- **Benchmark** — `benchmark_scripts/benchmark_zipcache.py` (offline-synthetic,
  loads no model). **Not yet run** on hardware for committed numbers.
- **Honest scope:** proxy weakness (key-norm, not true attention scores) is stated in
  all docs; no model-level benchmark run yet.

## [0.17.0] — 2026-06-29

### Added — GEAR: error-feedback KV cache (`method="gear"`)

- **`veloxquant_mlx.cache.gear_cache.GEARKVCache`** — the repo's first
  **error-feedback** cache. *Inspired by, not a faithful port of,* "GEAR: An
  Efficient KV Cache Compression Recipe for Near-Lossless Generative Inference of
  LLM" (Kang et al., arXiv:2403.05527). Every other method picks a bit-width (or
  a cache layout) and lives with the quantization error; GEAR makes *any*
  ultra-low-bit base quantizer near-lossless by reconstructing what it threw away
  via the three-part decomposition `X ≈ Quant_b(X) + L·R + S`: an ultra-low-bit
  base group quant, a **low-rank** approximation of the quantization residual
  `E = X − dequant(Quant_b(X))`, and a **sparse** matrix correcting the
  top-magnitude outlier entries the low-rank term cannot absorb. Unlike CacheGen
  (reconstruction identical to group quant), GEAR's reconstruction genuinely
  **recovers quality** the base bit-width loses.
- **Adaptation:** the residual SVD is computed per `update_and_fetch` call on the
  tensor the cache holds (reusing the SVDq/PALU prefill-SVD pattern), and GEAR's
  fused streaming-dequant CUDA kernel is **not** ported — we reconstruct fp16
  then call MLX SDPA, so the *stored* cache shrinks but attend-time peak memory
  does not. The base quant is borrowed from CacheGen and the truncated-SVD helper
  (`_quant_utils._truncated_svd`) is shared with SVDq/PALU.
- Primitives in `veloxquant_mlx/quantizers/gear.py`: `quantize_base`, `residual`,
  `lowrank_error`, `sparse_outliers`, `gear_compress`, `gear_reconstruct`,
  `gear_bytes`, `base_only_bytes`, `gear_quant_dequant` (+ `GEARState`).
- Config: `gear_bits`, `gear_rank`, `gear_energy_threshold`,
  `gear_sparse_fraction`, `gear_group_size`, `gear_quantize_values`. Single-layer
  (no coordinator); `KVCacheBuilder.for_model()` propagates the `gear_*` fields
  automatically via `dataclasses.replace`.
- **Tests** — `tests/cache/test_gear_cache.py` (10) +
  `tests/quantizers/test_gear.py` (13): GEAR reconstruction MSE strictly below
  base-quant-alone on low-rank+outlier data; low-rank-alone and sparse-alone each
  help; `rank=0, sparse=0` collapses exactly to base group quant; rank-`r`
  residual recovered to `< eps`; sparse selection picks true top-magnitude
  entries; byte-accounting ordering `base_only ≤ compressed ≤ fp16`;
  `error_recovery_ratio` in `(0,1]`; values-off path; decode accumulation;
  determinism; build via both `create` and `for_model`.
- **Benchmark** — `benchmark_scripts/benchmark_gear.py` (offline-synthetic,
  loads no model). **Not yet run** on hardware for committed numbers.
- **Honest scope:** the stored cache shrinks but reconstruction is fp16 for SDPA,
  so attend-time peak memory is not reduced; the low-rank/sparse factors are
  overhead, so the rank must be low relative to the head dim (the GEAR premise) —
  reported honestly, never hidden.

## [0.16.0] — 2026-06-26

### Added — CacheGen: entropy-coded KV cache (`method="cachegen"`)

- **`veloxquant_mlx.cache.cachegen_cache.CacheGenKVCache`** — the repo's first
  **entropy-coded** cache. *Inspired by, not a faithful port of,* "CacheGen: KV
  Cache Compression and Streaming for Fast LLM Serving" (Liu et al., **SIGCOMM
  2024**, arXiv:2310.07240). Every other method packs codes at a fixed
  bit-width; CacheGen exploits token-wise locality (adjacent tokens' KV are
  similar) by applying a reversible token-delta transform to the quantized codes
  and compressing the low-entropy residual stream toward its Shannon entropy.
  Reconstruction is identical to plain group quant (lossless over the codes).
- **Adaptation:** rather than ship a serial range codec (which would bottleneck
  MLX's parallel decode), the entropy-coded byte size is modelled from the
  measured symbol entropy of the delta stream and **capped at the fixed-width
  packed size** — a real coder falls back to raw packing when the stream is
  incompressible, so savings are never negative (exactly 0% on iid data, ~10–17%
  on token-correlated data).
- Primitives in `veloxquant_mlx/quantizers/cachegen.py`: `quantize_to_codes`,
  `dequant_codes`, `token_delta`, `symbol_entropy_bits`, `entropy_coded_bytes`,
  `fixed_width_bytes`, `cachegen_quant_dequant`.
- Config: `cachegen_bits`, `cachegen_group_size`, `cachegen_use_delta`.
- **Tests** — `tests/cache/test_cachegen_cache.py` (12) +
  `tests/quantizers/test_cachegen.py` (9): lossless reconstruction vs group
  quant, reversible token-delta, delta-entropy < raw-entropy on correlated data,
  positive savings on correlated / never-negative on iid, entropy primitives
  (0 for constants, 1 bit for 50/50, bounded by log2-alphabet), byte-accounting
  ordering, decode, determinism.
- **Benchmark** — `benchmark_scripts/benchmark_cachegen.py` (offline entropy
  harness + throughput vs KIVI/fp16). **Not yet run.**

### Added — MiniCache: cross-layer depth-dimension merge (`method="minicache"`)

- **`veloxquant_mlx.cache.minicache_cache.MiniCacheKVCache`** +
  **`MiniCacheCoordinator`** — cross-layer compression in the **depth
  dimension**. *Inspired by* "MiniCache: KV Cache Compression in Depth Dimension
  for Large Language Models" (Liu et al., **NeurIPS 2024**, arXiv:2405.14366).
  Adjacent middle-to-deep layers have nearly identical KV directions, so a pair
  is merged into one shared **SLERP**-interpolated direction plus each layer's
  own per-token magnitude (a pair costs ~one layer). High-divergence token pairs
  are kept unmerged (the retention set). A different route to inter-layer
  redundancy than XQuant — XQuant reuses quantized *codes*, MiniCache merges the
  *tensors*.
- **Adaptation:** faithful to the magnitude/direction SLERP + token retention;
  integrated via a shared coordinator (the XQuant pattern) rather than a modified
  attention forward. The primary layer publishes its KV so the later-arriving
  merge layer can perform the merge — both then reconstruct from the shared
  direction.
- Primitives in `veloxquant_mlx/quantizers/minicache.py`: `pair_layers_depth`,
  `to_mag_dir`, `slerp`, `merge_pair`, `reconstruct_layer`, `merge_similarity`.
- Config: `minicache_start_frac`, `minicache_group_size`,
  `minicache_retention_threshold`, `minicache_slerp_t`, `minicache_max_ctx`.
- **Tests** — `tests/cache/test_minicache_cache.py` (11) +
  `tests/quantizers/test_minicache.py` (11): role assignment (early all primary,
  deep has merge), SLERP endpoints/unit-norm/collinear-fallback, similar layers
  merge MSE < 2e-4 with 0% retention, opposite directions 100% retained and
  reconstructed exactly, magnitude preservation, `n_retained+n_merged==total`,
  degenerate lossless passthrough, coordinator `max_ctx` guard, determinism.
- **Benchmark** — `benchmark_scripts/benchmark_minicache.py` (offline merge-
  quality harness + throughput vs XQuant/KIVI/fp16). **Not yet run.**

### Honest scope

- Both are **storage**-compression methods: CacheGen's entropy coding and
  MiniCache's merge reduce stored cache size but reconstruct fp16 for SDPA, so
  neither reduces working-set memory at attend time. On Apple Silicon's
  bandwidth-bound decode they are lower-leverage than the low-rank (PALU/SVDq)
  and quantization methods.
- Quality evidence is unit-test level (synthetic data); no model-level benchmark
  or downstream-task evaluation has been run.

## [0.15.0] — 2026-06-26

### Added — PALU: true low-rank latent storage for keys *and* values (`method="palu"`)

- **`veloxquant_mlx.cache.palu_cache.PALUKVCache`** — the first method in the
  suite where the KV cache *itself* stays low-rank. *Inspired by, not a faithful
  port of,* "PALU: Compressing KV-Cache with Low-Rank Projection" (Chang et al.,
  **ICLR 2025**, arXiv:2407.21118). At prefill it partitions the attention heads
  into `palu_n_head_groups` contiguous groups and fits one shared projection per
  group via group-head SVD (PALU's G-LRD), then stores the projected codes
  `[S, r]` **directly** — full fp16 keys/values are reconstructed only at attend
  time. The latents are mixed-bit quantized (top-25% of channels by singular
  value at 4-bit, the rest at 2-bit, reusing the SVDq latent coder) for a
  full-KV effective rate below 1 bit/element on low-rank data. Unlike SVDq
  (keys-only, reconstructs full fp16 and so wins on byte-accounting/bandwidth),
  PALU bypasses the parent `mlx_lm` fp16 ring buffer entirely and tracks its own
  offset — the stored-cache win is real.
- **`veloxquant_mlx.quantizers.palu`** — pure primitives `head_group_bounds`,
  `group_head_svd`, `project_to_latent`, `reconstruct_from_latent`,
  `quantize_latent`.
- **`KVCacheConfig`** — new fields `palu_rank`, `palu_energy_threshold`
  (default 0.90), `palu_n_head_groups` (default 4), `palu_hi_bit`, `palu_lo_bit`,
  `palu_hi_fraction`, `palu_group_size`, `palu_quantize_values` (default True;
  `False` → low-rank-only with fp16 latents).
- **Tests** — `tests/cache/test_palu_cache.py` (13) + `tests/quantizers/test_palu.py`
  (9): factory dispatch, no-`.bits`-leak, group projections stored,
  prefill/decode shape, the **latent-storage assertion** (buffers hold `[S, r]`,
  parent `keys is None`), PALU-beats-naive-2bit on **both** K and V, decode
  accumulation + offset growth, both-tensors-compressed accounting,
  low-rank-only values, sub-2-bit effective rate, energy-threshold rank,
  head-grouping, group-SVD subspace recovery, determinism.
- **Benchmark** — `benchmark_scripts/benchmark_palu.py` (fp16 / KIVI-2bit /
  SVDq / PALU-LR-only / PALU-LR+mixed / PALU-aggressive) plus an offline
  full-KV reconstruction-MSE harness. **Not yet run** — no throughput or
  compression figures are claimed for this method until its `results.json` is
  committed.

### Fixed

- `KVCacheBuilder.for_model()` now propagates **all** method-specific config
  fields (`svdq_*`, `kitty_*`, `kvquant_*`, `palu_*`, …) to each per-layer cache
  via `dataclasses.replace`. Previously it rebuilt the per-layer config field by
  field and silently dropped method hyperparameters, so any method built through
  `for_model` ran with default hyperparameters regardless of the user's config.

### Honest scope

- PALU's fused low-rank-reconstruction attention kernel is **not** ported — we
  reconstruct fp16 then call MLX SDPA. The storage is low-rank, but the working
  set during attention is briefly the reconstructed fp16 K/V, so peak memory at
  attend time is not reduced — only the stored cache size. Documented as a known
  simplification.
- Quality evidence is unit-test level (synthetic low-rank data); no model-level
  benchmark or downstream-task evaluation has been run.

## [0.14.0] — 2026-06-25

### Added — KVQuant-NUQ: non-uniform quantization + outlier isolation (`method="kvquant"`)

- **`veloxquant_mlx.cache.kvquant_cache.KVQuantKVCache`** — *Inspired by, not
  a faithful port of,* "KVQuant: Towards 10 Million Context Length LLM
  Inference with KV Cache Quantization" (arXiv:2401.18079, NeurIPS 2024).
  Implements the two cache-observable pillars: a non-uniform quantization
  (NUQ) datatype fit online via Lloyd-Max iterations, plus dense/sparse
  outlier isolation that carves the top-magnitude elements out to an fp16
  side-channel. Matches KVQuant's per-channel-keys / per-token-values
  quantization axis asymmetry (the same axes KIVI uses). Pre-RoPE key
  quantization (the paper's third pillar) is out of scope — a cache wrapper
  only sees post-RoPE keys.
- **`veloxquant_mlx.quantizers.kvquant`** — the NUQ level-fitting and
  outlier-isolation primitives.
- **`KVCacheConfig`** — new fields `kvquant_bits` (default 3),
  `kvquant_outlier_fraction` (default 0.01), `kvquant_group_size` (default
  32), `kvquant_lloyd_iters` (default 8), `kvquant_refit_interval` (default
  0 — levels are fit once at prefill and frozen; a positive value re-fits
  every N decode steps).
- **Tests** — `veloxquant_mlx/tests/cache/test_kvquant_cache.py` (15 tests
  at introduction).
- **Benchmark script** — `benchmark_scripts/benchmark_kvquant.py`.

### Honest scope

- Pre-RoPE key quantization is not implemented (needs a model-forward hook,
  outside the cache contract).
- Level fitting is online/zero-calibration, not offline calibration-set
  fitting as in the paper.
- Attention-aware sensitivity weighting is not implemented (needs attention
  scores, which a cache wrapper does not see).

## [0.13.0] — 2026-06-25

### Added — XQuant: cross-layer KV cache reuse (`method="xquant"`)

- **`veloxquant_mlx.cache.xquant_cache.XQuantKVCache`** +
  **`veloxquant_mlx.cache.xquant_coordinator.XQuantCoordinator`** — *Inspired
  by* "XQuant: Achieving Ultra-Low Bit KV Cache Quantization with Cross-Layer
  Compression" (arXiv:2510.11236, EMNLP 2025); faithful to the cross-layer
  reuse core, adapted at the integration boundary via a shared coordinator
  rather than a modified attention forward pass. Adjacent layers are paired
  at build time (`pair_layers`) into an anchor and a reuse role: the anchor
  quantizes K/V with asymmetric group quantization and publishes its integer
  codes to the coordinator; the reuse layer fetches the paired anchor's codes
  for the same token range and fits only its own per-group scale/zero to
  correct cross-layer drift — never storing a full code tensor of its own.
  The first method in the suite to exploit *inter-layer* redundancy. Both
  keys and values are compressed.
- **`veloxquant_mlx.quantizers.xquant`** — the anchor/reuse quantization
  primitives.
- **`KVCacheConfig`** — new fields `xquant_group_size` (default 2, layers per
  anchor/reuse pair), `xquant_base_bits` (default 2), `xquant_residual_bits`
  (default 0 — pure reuse), `xquant_group_quant_size` (default 32),
  `xquant_max_ctx` (default 8192, coordinator per-group token budget).
- **Tests** — `veloxquant_mlx/tests/cache/test_xquant_cache.py` (16 tests at
  introduction).
- **Benchmark script** — `benchmark_scripts/benchmark_xquant.py`.

### Honest scope

- With no coordinator supplied (a single isolated layer), the cache
  degenerates to a plain anchor — documented as a unit-testing convenience,
  not the intended deployment shape.

## [0.12.0] — 2026-06-24

### Added — AdaKV-proxy: per-head adaptive bit allocation (`method="adakv"`)

- **`veloxquant_mlx.cache.adakv_cache.AdaKVCache`** — a proxy adaptation of
  "Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for
  Efficient LLM Inference" (arXiv:2407.11550, 2024), documented as
  "AdaKV-proxy" rather than a faithful port. Layers on top of KIVI-style
  group quantization: ranks attention heads by running per-head key-norm
  variance and solves a per-head bit assignment so the average bits/element
  across heads hits a configured target, recomputed every step by default.
  Complements Kitty's per-channel axis with a per-head axis. Key-only;
  values stay fp16.
- **`veloxquant_mlx.quantizers.adakv`** — the per-head bit-assignment
  primitives.
- **`KVCacheConfig`** — new fields `adakv_target_avg_bits` (default 2.0),
  `adakv_lo_bit` (default 2), `adakv_mid_bit` (default 3), `adakv_hi_bit`
  (default 4), `adakv_group_size` (default 32), `adakv_update_interval`
  (default 1 — the field is wired but the bit assignment is recomputed every
  step regardless of this value; documented as a future optimisation, not a
  current behavior).
- **Tests** — `veloxquant_mlx/tests/cache/test_adakv_cache.py` (14 tests at
  introduction).
- **Benchmark script** — `benchmark_scripts/benchmark_adakv.py`.

### Honest scope

- True Ada-KV head-adaptive *eviction* budget (the paper's actual mechanism)
  is not implemented — it needs softmax attention scores a cache wrapper
  doesn't see. Cross-layer budget sharing is likewise not implemented.

## [0.11.0] — 2026-06-23

### Added — Kitty: dynamic channel-wise mixed-precision key cache (`method="kitty"`)

- **`veloxquant_mlx.cache.kitty_cache.KittyKVCache`** — *Inspired by, not a
  faithful port of,* "Kitty: Plug-and-Play Continuous Batching with Dynamic
  Token Selection" (arXiv:2511.18643, Nov 2025, unreviewed preprint). Ranks
  key channels by running variance (updated incrementally from prefill
  accumulators) and routes the top `kitty_hi_fraction` of channels to
  `kitty_hi_bit`, the rest to `kitty_lo_bit`, via asymmetric group
  quantization. Zero calibration. Key-only; values stay fp16. Default
  configuration gives an effective 2.5 bits/element (6.4× key bandwidth
  reduction).
- **`veloxquant_mlx.quantizers.kitty`** — the channel-ranking and
  mixed-precision quantization primitives.
- **`KVCacheConfig`** — new fields `kitty_hi_fraction` (default 0.25),
  `kitty_hi_bit` (default 4), `kitty_lo_bit` (default 2), `kitty_group_size`
  (default 32).
- **Tests** — `veloxquant_mlx/tests/cache/test_kitty_cache.py` (12 tests at
  introduction).
- **Benchmark script** — `benchmark_scripts/benchmark_kitty.py`.

## [0.10.0] — 2026-06-21

### Added — SVDq: sub-2-bit key cache via offline SVD (`method="svdq"`)

- **`veloxquant_mlx.cache.svdq_cache.SVDqKVCache`** — *Inspired by, not a
  faithful port of,* "SVDq: Singular Value Decomposition-based KV Cache
  Quantization" (arXiv:2502.15304, Feb 2025, unreviewed preprint). At
  prefill, computes a truncated SVD of the incoming key batch, stores the
  right singular vectors and mean key as layer state, and projects keys into
  that latent space. Latents are mixed-precision group quantized (top-25%
  of channels by singular value at 4-bit, rest at 2-bit). Decode tokens
  project into the already-fitted latent space. Key-only — values stay fp16
  throughout (the source material notes values have weaker low-rank
  structure). Default configuration gives an effective ~1.25 bits/element.
- **`veloxquant_mlx.quantizers.svdq`** — the SVD-fitting and latent
  quantization primitives.
- **`KVCacheConfig`** — new fields `svdq_rank` (default `None` → energy
  threshold), `svdq_energy_threshold` (default 0.95), `svdq_hi_bit` (default
  4), `svdq_lo_bit` (default 2), `svdq_hi_fraction` (default 0.25),
  `svdq_group_size` (default 32).
- **Tests** — `veloxquant_mlx/tests/cache/test_svdq_cache.py` (12 tests at
  introduction).
- **Benchmark script** — `benchmark_scripts/benchmark_sink.py` (this release's
  commit also carried the sink-protection work described under
  [0.9.0](#090--2026-06-12) below).

## [0.9.0] — 2026-06-12

### Added — KVSink-adapted sink protection (`method="kivi_sink"`)

- **`veloxquant_mlx.cache.sink_cache.SinkProtectedKVCache`** — dynamic
  attention-sink protection layered on KIVI group quantization. *Inspired
  by, not a faithful port of,* "KVSink: Understanding and Enhancing the
  Preservation of Attention Sinks in KV Cache Quantization for LLMs"
  (Su & Yuan, **COLM 2025**, arXiv:2508.04257): the paper detects sinks via
  hidden-state outlier channels at a model-specific emergence layer, which
  cache wrappers cannot see; this implementation uses the cache-observable
  proxy of **anomalously high key L2-norm** (mean over KV heads, running
  top-k of absolute positions). Selected tokens are kept fp16 and —
  critically, per the paper — **excluded from quantization-parameter
  calibration** (sink rows are replaced by the nearest non-sink row before
  group min/max is computed; without this, a large-magnitude sink inflates
  its group's scale and ruins every neighbor even though the sink itself is
  restored — our tests reproduce that failure when calibration exclusion is
  omitted).
- **`KVCacheConfig.n_sink_tokens`** — new field (default 5, the paper's k).
  Composes with KIVI's `residual_length` window; byte accounting tracks
  `sink_fp16_bytes` separately from `residual_fp16_bytes` with no double
  counting. `n_sink_tokens=0` reproduces plain KIVI bit-for-bit (tested).
- **Tests** — `tests/cache/test_sink_cache.py` (9 tests): planted-sink
  detection + bit-exact fp16 preservation; sink-protected MSE < plain KIVI
  at equal bit-width; **dynamic selection MSE < Preserve-First-N at equal
  fp16 budget** (the KVSink paper's central claim, reproduced at cache
  level on synthetic planted-sink data); accounting partition; determinism.
  Full suite: **344 passed / 348 collected** (4 pre-existing flaky VecInfer
  parity tests, unrelated).
- **Benchmark script** — `benchmark_scripts/benchmark_sink.py` (fp16 /
  KIVI-2bit / +sink k=5 / +sink k=20, long-prompt protocol). **Not yet
  run** — no throughput or compression figures are claimed for this method
  until its `results.json` is committed.

### Honest scope

- Known v1 limitation: sink selection is **prefill-dominant** — tokens
  quantized in earlier calls are not retroactively restored if they later
  qualify as sinks. Sinks emerge among early tokens in practice, which
  arrive in the prefill block where protection is fully effective.
- Quality evidence is unit-test level (synthetic planted sinks); no
  model-level benchmark or downstream-task evaluation has been run.

## [0.8.0] — 2026-06-10

### Added — KIVI: tuning-free asymmetric group quantization (baseline)

- **`veloxquant_mlx.quantizers.kivi.KIVIQuantizer`** — re-implementation of
  "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache" (Liu, Yuan
  et al., **ICML 2024**, arXiv:2402.02750). Deterministic asymmetric min/max
  group quantization: **per-channel keys** (group along the token axis) and
  **per-token values** (group along the channel axis). No codebook training,
  no rotation, no RNG. Registered as `"kivi"` in `QuantizerRegistry`.
- **`veloxquant_mlx.cache.kivi_cache.KIVIKVCache`** — mlx_lm
  `update_and_fetch` wrapper. Keeps the most-recent `residual_length` tokens
  in fp16 (KIVI's residual window) and quantizes only tokens that age out.
  Full byte-accounting (`compressed_key_bytes`, `fp16_key_bytes`,
  `residual_fp16_bytes`); never exposes `.bits`. Selectable via
  `KVCacheConfig(method="kivi", bit_width_inlier=2, kivi_group_size=32,
  residual_length=32)`.
- **`KVCacheConfig.kivi_group_size`** — new field (default 32).
- **Benchmarks** — `benchmark_scripts/benchmark_kivi.py` records throughput,
  peak memory, and realized key / full-KV compression with a **real fp16
  baseline timing** and a `hardware` block, under
  `figures/kivi/<model>/results.json`. Measured on Llama-3.2-3B, Qwen2.5-7B,
  Mistral-7B (Apple M4): **KIVI-2bit ≈ 5.8× key / ≈ 4× full-KV at 100–106%
  of fp16 throughput**.
- **Figures** — `scripts/plot_kivi.py` emits four figures (compression vs
  quality, throughput, analytic memory-at-scale, KIVI-vs-VecInfer) +
  `figures/kivi/results_summary.json`, all read from committed JSONs.
- **Tests** — `tests/quantizers/test_kivi.py` and
  `tests/cache/test_kivi_cache.py`: shape/dtype, deterministic seeded
  reconstruction cosine/SNR per bit-width, monotone-quality-in-bits,
  residual-window correctness, byte-accounting, no-`.bits`-leak. **+25 tests
  (334/339 pass; the 5 failures are the pre-existing flaky VecInfer parity
  tests documented in `paper/EVIDENCE_TABLE.md`, unrelated to KIVI).**

### Honest scope

- KIVI's published *speedup* is a CUDA kernel that does not port to Metal; on
  Apple Silicon the win is **memory**, not raw speed.
- Compression only manifests once context exceeds the residual window; at
  short prompts the whole prefill stays fp16 (realized ratio 1.0×).
- Peak runtime memory is **not** reduced (keys dequantize to fp16 before SDPA).
- KIVI-2bit is genuinely lossy on raw keys (synthetic cosine ~0.93); VecInfer
  compresses harder. KIVI's role is the recognized, calibration-free baseline.

## [0.5.1] — 2026-05-25

### Added — Metal compute kernels for VecInfer (Phase 1)

- **`veloxquant_mlx.metal`** — new subpackage with hand-written Metal
  Shading Language shaders that replace pure-MLX hot paths in
  `VecInferKVCache`. JIT-compiled on first use via `mx.fast.metal_kernel`.
  - `vecinfer_quantize_metal` — fused nearest-centroid argmin. Squared
    distance is accumulated in thread-local registers so the kernel never
    materializes the `[chunk, n_centroids, sub_dim]` diff tensor that
    OOMed Falcon3-7B-style configurations on the pure-MLX path.
    **Measured: 6.9–13× speedup, 98% peak-memory reduction at the OOM
    trigger shape (head_dim=256, n_centroids=256, sub_dim=4).**
  - `vecinfer_dequant_metal` — bit-exact drop-in for `dequantize_vq`.
    Ships at MLX `mx.take` parity (no speedup); included as a building
    block for the Phase-2 fused dequant+SDPA kernel.
  - `metal_available()` capability probe.
- **`KVCacheConfig.use_metal_kernels`** — three-state opt-in flag.
  `None` (default) auto-detects, `True` requires Metal, `False` forces
  the pure-MLX path for debugging/parity testing.
- **`VecInferKVCache`** now dispatches to the Metal kernels when
  available — zero public-API change. Existing benchmark scripts pick
  up the speedup automatically.
- **Tests**: `veloxquant_mlx/tests/cache/test_vecinfer_metal_parity.py`
  — 7 new tests covering flag resolution, shape/dtype preservation,
  reconstruction-MSE parity vs pure-MLX, no `.bits` leak, byte-account
  consistency, head_dim=256 sanity. **All 212 tests pass.**
- **Scripts** (`scripts/`):
  - `metal_quantize_proof.py` — correctness + speedup + memory benchmark.
  - `metal_dequant_proof.py` — same for the dequant kernel.
  - `metal_end_to_end_smoke.py` — `mlx_lm.generate` parity smoke test.
  - `metal_falcon3_unblock.py` — Falcon3-7B-shape sanity check.

### Notes

- Phase 2 (fused dequant+SDPA so fp16 keys are never materialized) is
  scoped but not yet implemented.
- The dequant kernel is at-parity with MLX's tuned `mx.take`; the win
  here is the quantize kernel.

## [0.5.0] — 2026-05-23

### Added — VecInfer (vector quantization with outlier-suppressing dual transform)

- **`veloxquant_mlx.allocators.vecinfer`** — algorithmic primitives for
  VecInfer (arxiv:2510.06175, Yao et al. 2025):
  - `calibrate_smooth_factors(keys)` → per-(head, channel) `lambda_i = sqrt(max|K_i|)`.
  - `walsh_hadamard_matrix(d)` → orthonormal rotation; `d` must be power-of-2.
  - `apply_dual_transform_keys / queries` → preserve `q @ K.T` under
    smooth + Hadamard (Eq. 7), with GQA fallback when smooth was
    calibrated on more heads than the cache stores.
  - `train_codebook`, `quantize_vq`, `dequantize_vq` → product VQ with a
    pure-numpy Lloyd's k-means.
  - `compute_query_lut` → optional fused-score fast path.
- **`veloxquant_mlx.cache.vecinfer_cache.VecInferKVCache`** — mlx_lm
  `update_and_fetch` wrapper that quantizes and immediately dequantizes
  keys/values so downstream SDPA sees standard fp16 tensors. Tracks
  `compressed_key_bytes`, `fp16_key_bytes`, `codebook_bytes`,
  `assigned_avg_bits`. Selectable via `KVCacheConfig(method="vecinfer", ...)`.
- **Benchmarks**: 8× key compression at 2-bit, 16× at 1-bit on
  Llama-3.2-1B/3B-Instruct-4bit. Plots and `results.json` under
  `figures/vecinfer/<model>/`. Run:
  `PYTHONPATH=. python benchmark_scripts/benchmark_vecinfer.py --model <hf-id>`
- **Tradeoff**: throughput drops vs fp16 (the paper's CUDA kernel fusion
  is not portable to Metal). The win on Apple Silicon is memory
  compression, not raw speed.
- 18 new tests (`tests/allocators/test_vecinfer.py`,
  `tests/cache/test_vecinfer_cache.py`).

---

## [0.3.6] — 2026-05-17

### Breaking Change — Package namespace renamed

- **`mlx_kv_quant` → `veloxquant_mlx`**: The Python import namespace now
  matches the PyPI distribution name `VeloxQuant-MLX`. All imports must be
  updated: `from mlx_kv_quant import ...` → `from veloxquant_mlx import ...`.
  No backward-compatibility shim is provided; this is a clean break at pre-1.0.

---

## [0.3.5] — 2026-05-16

### Added — RateQuant becomes a first-class library feature

- **`veloxquant_mlx.allocators.allocate_bits_ratequant`** — RateQuant Theorem 2
  closed-form reverse-waterfilling allocator (arxiv:2605.06675). Given a list
  of per-layer sensitivities and a fractional `target_avg_bits`, returns an
  integer-valued list of bit-widths whose mean exactly matches the target.
  Defaults match the paper's RVQ-fitted β=3.5; configurable per quantizer.
- **`veloxquant_mlx.allocators.calibrate_layer_sensitivities`** — one-pass
  activation-norm probe. Runs 8 default calibration prompts (overridable),
  collects per-token squared key L2 norm via a transparent KV-cache subclass.
  Returns one float per attention layer; ratios above ~2× indicate
  RateQuant will deliver measurable gains.
- **`veloxquant_mlx.allocators.fit_distortion_curve`** — least-squares fit of
  `D(b) = α·β^(-b)` on synthetic unit-norm Gaussian keys. Use this if
  adapting the allocator to a different quantizer family (paper reports
  β≈5.0 for KIVI/QuaRot vs 3.5 for TurboQuant).
- **`KVCacheConfig.bit_width_inlier`** now accepts `int | list[int]`.
  When a list is supplied, `KVCacheBuilder.for_model(model, config)` consumes
  element `i` for layer `i`. Length mismatch raises `QuantizerConfigError`.
  `KVCacheFactory.create()` continues to require an int (the list path
  dispatches through `for_model` to per-layer factory calls).
- **`veloxquant_mlx.cache.turboquant_rvq_cache.TurboQuantRVQKVCache`** —
  library-grade mlx_lm-compatible cache wrapper around `TurboQuantRVQ`.
  Exposes `compressed_key_bytes`, `fp16_key_bytes`, and `assigned_bits`
  (never `bits` — that name collides with mlx_lm's quantized-SDPA dispatch).
- **`veloxquant_mlx.observers.KeyNormObserver`** and `KeyNormReport` —
  event-driven observer that accumulates per-token key L2 norm² and reports
  mean / min / max plus a `heterogeneity_ratio` property (predicts RateQuant
  benefit).
- **`turboquant_rvq` registered** in `KVCacheFactory.create()` — users can
  now configure RVQ via `method="turboquant_rvq"` in `KVCacheConfig` without
  manually constructing the cache class.
- **27 new tests** across `tests/allocators/`, `tests/observers/`, and
  `tests/cache/test_turboquant_rvq_cache.py`. Full suite: 187 passing.

### Changed
- `KVCacheBuilder.with_bit_width(inlier=...)` now accepts a list for
  per-layer RateQuant allocations.
- Top-level package re-exports `allocate_bits_ratequant`,
  `calibrate_layer_sensitivities`, `fit_distortion_curve`,
  `KeyNormObserver`, and `KeyNormReport`.
- `pyproject.toml`: version 0.3.5; added `maintainers`, `Author`, `Changelog`,
  `Documentation` URLs so PyPI displays attribution cleanly.

### Results (RateQuant V2 trial — 2 models on Apple M4 24 GB)

| Model | fp16 | RVQ 1-bit | **RVQ + RateQuant V2** (b̄=1.5) | sensitivity ratio |
|---|---|---|---|---|
| Falcon3 7B | 22.9 | 23.1 | **22.8 (100%)** at 5.22× | 6.48× |
| Gemma3 4B | 39.8 | 37.8 | **36.3 (91%)** at 5.22× | 14.39× |

> Per-layer bit allocations from 1.6s real-activation calibration:
> Falcon3 = 14/14 (b=2/b=1); Gemma3 = 3/11/20 (b=3/b=2/b=1).
> Source figures: [`figures/2026-05-16/`](figures/2026-05-16/).

### Known limitations vs paper
- **Per-head granularity** not implemented (paper: L×H groups, ours: L).
  mlx_lm's cache is per-layer; adding per-head requires splitting the cache
  layout. Estimated gain left on the table: ~30% of the paper's headline
  improvement.
- **Gradient-based sensitivity** not implemented (paper uses gradient,
  notes activation is ~1 PPL worse but both beat uniform). Gradient requires
  backprop through `mlx_lm.generate`, which is not currently practical.
- **K/V separate budgets** not implemented (paper's biggest single fix on
  KIVI). Our cache currently only quantizes keys; values pass through fp16.

## [0.3.4] — 2026-05-15

### Added
- **`OutlierTokenRVQMLXKVCache`** (arxiv:2505.10938, ACL 2025) — RVQ 1-bit
  cache that routes high-L2-norm "sink" tokens through an fp16 side buffer
  at prefill. Vectorized mask-blend implementation (no scatter) keeps decode
  S=1 overhead-free. Catches 0.05–0.09% of tokens on Phi-4, Qwen3, Llama,
  Gemma3 — exactly the sink-token pattern the paper predicts.
- **`RateQuantRVQMLXKVCache`** (arxiv:2605.06675) — per-layer integer bit
  allocation via reverse-waterfilling on a fitted distortion curve
  D(b) = α·β^(-b). Computed once at construction, zero inference overhead.
  Uses `.assigned_bits` (not `.bits`) to avoid triggering mlx_lm's quantized
  SDPA path that expects a different cache layout.
- **`benchmark_scripts/outlier_ratequant_core.py`** — 4-config figure
  pipeline (fp16, RVQ 1-bit, RVQ 1-bit + Outlier, RVQ + RateQuant) with
  a dedicated palette and the same 6-PNG layout as `_generate_figures_v3`.
- **`benchmark_scripts/run_outlier_ratequant.py`** — 8-model × 4-config
  benchmark runner with subprocess isolation. Outputs to
  `figures/outlier_token_ratequant/<model>/`.
- **`docs/MEMORY_CONSTRAINT_FINDINGS.md`** — documents the Qwen2.5-32B
  memory-headroom constraint on 24 GB Apple M4 and the watchdog mechanism
  added to protect the GPU from OOM-driven kernel events.
- **`.github/workflows/copyright-watch.yml`** — weekly GitHub Actions job
  that searches the public code index for distinctive class names
  (TurboQuantRVQMLXKVCache, OutlierTokenRVQMLXKVCache, etc.) and fails
  the workflow on any hit, triggering an email per GitHub notification
  settings.
- **`NOTICE`** — explicit attribution-requirements notice that strengthens
  the MIT license terms for DMCA purposes.

### Results (OTRQ sweep, 7 of 8 models, Apple M4 24 GB)

Outlier-Token RVQ matches or **beats fp16 throughput** on 5 of 7 models at
7.5× compression:

| Model | fp16 | RVQ 1-bit | RVQ 1-bit + Outlier | vs fp16 |
|---|---|---|---|---|
| Mistral 7B | 21.4 | 21.9 | **22.2** | **104%** |
| Phi-4 | 10.3 | 9.1 | **11.3** | **110%** |
| Qwen3 4B | 38.9 | 34.7 (187 tok) | **35.7 (196 tok)** | 92% + better completeness |
| Qwen3 8B | 19.6 | 17.1 | **20.3** | **104%** |
| Gemma3 4B | 35.9 | 34.7 | **36.5** | **102%** |
| Llama 3.1 8B | 18.8 | 17.5 | 17.9 | 95% |
| Falcon3 7B | 23.4 | 22.5 | 21.8 | 93% |

Qwen2.5-32B-Instruct-4bit could not complete any non-fp16 OTRQ config on
24 GB unified memory — see `docs/MEMORY_CONSTRAINT_FINDINGS.md`.

### Engineering note
- **Watchdog for large-model runs**: a memory-pressure poller
  (`/tmp/memory_watchdog.sh`) terminates the benchmark process tree if
  free + inactive memory drops below 1 GB. Validated: the watchdog caught
  the Qwen2.5-32B run at 891 MB free and killed cleanly before MLX could
  fault the Metal heap.

## [0.3.3] — 2026-05-12

### Added
- **RVQ 1-bit quantizer** — `TurboQuantRVQ(b=1)` is now fully supported.
  Stage 1 is a 2-level sign quantizer ({−0.798, +0.798} Gaussian Lloyd-Max);
  stage 2 applies a 2-level Laplacian correction to the sign-quantization error.
  Achieves **cosine 0.917 / SNR +7.6 dB** at d=128 on synthetic data, and
  **201 coherent tokens at 97–98% of fp16 throughput** on Mistral 7B and Qwen3 8B.
  Per-vector storage: `ceil(d / 4) + 2` bytes → **7.5× key compression** at d=128.
  Docstring updated with supported bit-widths (b=1, 2, 3+) and expected quality.
- **`benchmark_scripts/run_full_reports.py`** — model-agnostic 8-model × 6-config
  sweep orchestrator. Spawns one fresh Python subprocess per (model, config) to
  guarantee clean MLX graph state. Outputs `figures/2026-05-12/<model>/` with the
  full 6-figure v3 report. Idempotent: skips completed models/configs unless `--force`.
- **`_generate_figures_v3` + `run_benchmark_v3_from_results`** in `benchmark_core.py`
  — v3 figure pipeline extended to 6 configs (fp16 / TQ 2-3-4-bit / RVQ 2-bit ★ /
  RVQ 1-bit ★). New RVQ-1bit ★ traces appear in all 6 figures. Original v2 functions
  left untouched.
- **`benchmark_scripts/run_text_sweep.py`** — lightweight sweep runner used for
  fp16/RVQ-1/RVQ-2/TQ-4 comparison across models; results go to `figures/updated_tests/text_sweep/`.
- **`benchmark_scripts/diagnose_vlm_key_stats.py`** — VLM key-distribution diagnostic.
  Hooks into each layer's `update_and_fetch` to capture real key tensors, then reports
  per-layer L2 norm (image vs text tokens), post-rotation kurtosis, and RVQ-2bit cosine.
  Saves histograms to `figures/updated_tests/qwen2_vl/key_stats/`.
- **`benchmark_scripts/benchmark_qwen2_vl.py`** rewritten with `--run-config` subprocess
  isolation mode. Fixes the MLX graph-reuse bug that caused 2nd+ configs to produce
  0 tokens in the same process.

### Changed
- **`_read_model_cfg()` in `benchmark_core.py`** — new helper that robustly reads
  `(head_dim, n_kv_heads, n_layers)` from any mlx_lm model, handling:
  - Standard text models (Mistral, Qwen3, Llama, Phi) via `model.args`.
  - VLM-style wrappers where `model.args.text_config` is a plain `dict` (Gemma3, Qwen2-VL).
  - GQA models (Gemma3) where `hidden_size // n_heads` gives the wrong `head_dim` —
    always uses direct `attn.head_dim` from layer inspection instead of derived formula.
- **`TurboQuantMLXKVCache` and `TurboQuantRVQMLXKVCache` `update_and_fetch`** —
  dtype-aware norm handling. Safe-norm threshold and scale factor now use `keys.dtype`
  (bfloat16 for Qwen2-VL-7B-bf16, float16 for most text models) instead of always
  casting to float16. Eliminates a redundant cast and preserves the wider exponent
  range of bfloat16 for large-norm image-patch keys.
- **`test_2bit_improvements.py`** — added RVQ b=1 synthetic check (`Extra TQ-RVQ (b=1 x2)`,
  cosine 0.9165) with assert `cosine > 0.80`.

### Fixed
- **Gemma3 `head_dim` detection** — `_read_model_cfg` previously derived `head_dim`
  as `hidden_size // num_attention_heads = 2560 // 8 = 320`, but Gemma3's actual
  per-head dimension is 256. Now reads `attn.head_dim` directly from the layer.
- **VLM benchmark prompt** — `benchmark_qwen2_vl.py` previously rejected the
  Qwen2-VL chat template (which ends with `<|im_start|>assistant\n`) and fell back
  to raw text, degrading quantized output quality. Now always uses the full chat
  template unconditionally.

### Results (v3 sweep, Apple M4 16GB, figures/2026-05-12/)

Full 6-config benchmark across 8 models (Apple M4 16GB):

| Model | fp16 tok/s | RVQ 1-bit ★ | RVQ 2-bit ★ | TQ 4-bit | RVQ 1-bit compr. | vs fp16 |
|---|---|---|---|---|---|---|
| Mistral 7B v0.3 | 23.3 | **22.2** (201 tok) | 22.5 (201) | 21.4 (201) | 7.53× | **95%** |
| Falcon3 7B | 24.0 | **23.1** (200 tok) | 22.7 (200) | 22.1 (200) | 7.76× | **96%** |
| Phi-4 | 11.9 | **11.8** (200 tok) | 11.7 (200) | 11.4 (200) | 7.53× | **99%** |
| Qwen3 4B | 40.2 | **34.3** (187 tok) | 35.0 (197) | 33.5 (199) | 7.53× | **85%** |
| Qwen3 8B | 20.5 | **21.1** (200 tok) | 20.7 (200) | 19.8 (200) | 7.53× | **103%** |
| Llama 3.1 8B | 22.0 | **21.5** (201 tok) | 20.9 (201) | 20.3 (201) | 7.53× | **98%** |
| Gemma3 4B | 32.5 | **30.5** (201 tok) | 29.2 (201) | 27.7 (201) | 7.76× | **94%** |
| Qwen2.5 32B | 3.7 | **3.9** (200 tok) | 4.2 (200) | 3.9 (200) | 7.53× | **107%** |

Notable: on Qwen3-8B, Phi-4, and Qwen2.5-32B, RVQ configs **match or exceed fp16 throughput** (all memory-bandwidth bound). At 32B scale, RVQ 2-bit achieves 4.2 tok/s vs fp16's 3.7 tok/s (114%) — the KV-cache compression benefit grows with model size. TQ single-pass 2-bit degrades severely on Qwen2.5-32B (5 tokens) and is not suitable for this model; RVQ consistently delivers full outputs across all models and bit-widths.

## [0.3.2] — 2026-05-12

### Added
- VLM support for **Qwen2-VL-7B-Instruct-bf16** via `build_vlm_caches()` and
  `KVCacheBuilder.for_model()`.
- `benchmark_scripts/benchmark_qwen2_vl.py` — VLM benchmark with image+text prompt
  capability (text-only path validated; image path requires mlx-vlm).

## [0.3.1] — 2026-05-10

### Changed
- README restructured with TOC, algorithm picker table, per-model benchmark tables,
  and throughput optimization journey. All emojis removed for plain-text rendering.
- Distribution metadata now reflects the new structure.

## [0.3.0] — 2026-05-10

### Added
- **`TurboQuantRVQ`** — two-pass Residual Vector Quantization quantizer that lifts
  2-bit cosine similarity from 0.69 → **0.98** and SNR from −0.5 dB → **13.2 dB**.
  Stage 1 uses N(0, 1/d) Lloyd-Max; stage 2 fits a Laplacian PDF on the per-coordinate
  residual. Total storage 2·b bits/dim. Registered as `turboquant_rvq` in the registry.
- **`AdaptiveScalarCodebook`** — wrapper that refits codebook centroids from observed
  post-rotation distribution after a calibration phase. Plumbed via
  `TurboQuantProd(use_adaptive_codebook=True)` and `TurboQuantProdAdaptive`.
- **Adaptive JL sketch dimension** — `TurboQuantProd.m_default(d, b)` now returns
  `d` at b ≤ 2 and `min(d, 64)` at b ≥ 3, doubling the QJL correction budget at 2-bit.
- **Optimization journey figure** — [`figures/updated_tests/optimization_journey.png`](figures/updated_tests/optimization_journey.png).
- **`OPTIMIZATION_FINDINGS.md`** — full writeup of bottleneck analysis and four-stage
  speedup attribution.
- **`benchmark_mistral7b_v2.py`** and **`benchmark_qwen3_4b_v2.py`** — 5-config v2
  benchmark scripts that include `TurboQuantRVQMLXKVCache` alongside the existing
  fp16/2/3/4-bit configurations.
- **`test_2bit_improvements.py`** — synthetic validation script with asserts for all
  three 2-bit accuracy improvements.

### Changed
- **Throughput parity with fp16** for quantized configs on memory-bound models:
  Mistral 7B RVQ 2-bit at 22.3 tok/s vs fp16 22.1 tok/s. Qwen3 4B RVQ 2-bit at
  36.0 tok/s vs fp16 39.2 tok/s (92% of fp16). Achieved via four sequential changes:
  1. Single shared quantizer with `(B·H·S, D)` flat batching (eliminates per-head Python loop).
  2. Hadamard rotation by default in benchmark wrappers (`use_hadamard=True`).
  3. Boundary-sum `quantize()` in `ScalarCodebook` (replaces broadcast-argmin).
  4. Dropped redundant fp32 ↔ fp16 casts in `update_and_fetch`.
- `ScalarCodebook.__init__` now sorts centroids and precomputes Voronoi boundaries
  in `self._boundaries_mx`. `quantize()` returns 100% index-match output vs the prior
  argmin path.
- `TurboQuantMLXKVCache` and `TurboQuantRVQMLXKVCache` in `benchmark_core.py` use a
  single shared quantizer instance instead of `n_kv_heads` separate ones.

### Performance
- Mistral 7B RVQ 2-bit: **17.7 → 22.3 tok/s** (+26%).
- Qwen3 4B RVQ 2-bit: **24.8 → 36.0 tok/s** (+45%).
- Boundary-sum quantize verified bitwise-identical to broadcast-argmin (100.00% index match on synthetic test).

### Quality
- RVQ 2-bit synthetic cosine **0.9766** preserved through every optimization step.
- Real-model output completeness preserved at every step:
  - Mistral 7B: 201/201 tokens across all 5 configs.
  - Qwen3 4B `<think>` mode: 199/200 tokens for RVQ 2-bit (vs 50/200 for single-pass 4-bit).

## [0.2.0] — 2025-05-07

### Added
- Published to PyPI as `VeloxQuant-MLX`
- `veloxquant` CLI entry point (alias for `mlx-kv-quant`)
- 2-bit quantization support in benchmark suite (11.6× compression ratio)
- Per-model benchmark scripts: Falcon3-7B, Mistral-7B, Qwen3-4B, Qwen3-8B, Qwen2.5-32B, Gemma-4, Phi-4
- `benchmark_core.py` unified benchmark runner with 6-figure report generation
- Validated across 7 models: near-lossless at 3-bit and 4-bit; 2-bit degrades gracefully

### Changed
- Package distribution name renamed from `mlx-kv-quant` → `VeloxQuant-MLX`
- Status classifier updated from Alpha → Beta

## [0.1.0] — 2025-04-01

### Added
- Initial implementation of TurboQuant KV cache quantization for Apple Silicon MLX
- PolarQuant and QJL algorithms
- Chain-of-Responsibility quantization pipeline
- Lloyd-Max scalar codebooks
- Random orthogonal rotation preconditioner
- Builder pattern (`KVCacheBuilder`) for fluent cache construction
- Observer framework (latency, memory, distortion)
- Precompute CLI for offline codebook generation
- Full test suite
