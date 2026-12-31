"""VecInfer KV cache wrapper for mlx_lm integration.

Wraps :mod:`veloxquant_mlx.allocators.vecinfer` primitives in the standard
``update_and_fetch`` cache protocol expected by mlx_lm. The cache:

* applies a per-(head, channel) smooth scaling + Walsh-Hadamard rotation to
  keys, suppressing outliers before product VQ;
* encodes transformed keys against a pre-trained codebook, immediately
  dequantizes (then inverse-transforms) so the downstream SDPA call sees
  fp16 keys;
* tracks compressed vs fp16 byte counts so benchmarks can report a
  realized compression ratio.

The paper's CUDA kernel fusion (Section 3.3) is NOT portable to MLX/Metal;
the win on Apple Silicon is memory compression, not speedup over fp16.

Per-token storage (keys) at codebook bit-width ``b_k`` and sub-vector
dimension ``d_k``: ``(D / d_k) * b_k / 8`` bytes — plus an amortized
codebook cost of ``2**b_k * d_k * 2`` bytes shared across all tokens.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import KVCache as _MLXKVCache

from veloxquant_mlx.allocators.vecinfer import (
    apply_dual_transform_keys,
    apply_dual_transform_queries,
    dequantize_vq,
    quantize_vq,
    walsh_hadamard_matrix,
)
from veloxquant_mlx.cache._mlx_lm_compat import get_mlx_kvcache_state, set_mlx_kvcache_state
from veloxquant_mlx.core.exceptions import QuantizerConfigError
from veloxquant_mlx.metal import metal_available
from veloxquant_mlx.metal.fused_sdpa import supports_shape as _fused_supports_shape

# Smallest smooth factor the Metal key kernel will divide by (``s > 1e-8f`` in
# vecinfer_encode_decode_full.metal); anything at or below it is rejected up front.
_SMOOTH_FLOOR = 1e-8


class VecInferKVCache(_MLXKVCache):
    """KV cache implementing VecInfer's dual-transform product VQ.

    Args:
        config: :class:`KVCacheConfig` with VecInfer-specific fields populated
            by :class:`KVCacheFactory.create`. Required fields:
            ``head_dim``, ``key_codebook_bits``, ``value_codebook_bits``,
            ``key_sub_dim``, ``value_sub_dim``. Optional: ``smooth_factors``
            (numpy or mx array; identity if absent), ``key_codebook``,
            ``value_codebook`` (random init if absent — for tests only).

    Notes:
        Storage layout deliberately delegates concatenation to mlx_lm's
        base ``_MLXKVCache``. We quantize + dequantize on the way in so
        that subsequent SDPA calls see a standard fp16 key tensor.

        Never exposes ``.bits`` — mlx_lm's SDPA checks
        ``hasattr(cache, "bits")`` to route to a different kernel path.
        We expose ``.assigned_avg_bits`` instead.
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        self._head_dim = int(config.head_dim)
        self._key_sub_dim = int(getattr(config, "key_sub_dim", 4))
        self._value_sub_dim = int(getattr(config, "value_sub_dim", 8))
        self._key_bits = int(getattr(config, "key_codebook_bits", 12))
        self._value_bits = int(getattr(config, "value_codebook_bits", 8))
        self._residual_length = int(getattr(config, "residual_length", 128))

        if self._head_dim < 1 or (self._head_dim & (self._head_dim - 1)) != 0:
            raise QuantizerConfigError(
                f"VecInferKVCache requires a power-of-2 head_dim (the Walsh-Hadamard "
                f"transform needs it); got head_dim={self._head_dim}. Models with "
                "head_dim 80/96 (e.g. Phi-2, Phi-3-mini) are not supported; use "
                "another method such as kivi or turboquant_rvq."
            )
        if self._head_dim % self._key_sub_dim != 0:
            raise QuantizerConfigError(
                f"VecInferKVCache: head_dim={self._head_dim} not divisible "
                f"by key_sub_dim={self._key_sub_dim}"
            )
        if self._head_dim % self._value_sub_dim != 0:
            raise QuantizerConfigError(
                f"VecInferKVCache: head_dim={self._head_dim} not divisible "
                f"by value_sub_dim={self._value_sub_dim}"
            )

        # Smooth factors: [n_heads, head_dim] or [head_dim] or None (identity)
        sm = getattr(config, "smooth_factors", None)
        if sm is None:
            self._smooth = None
        elif isinstance(sm, mx.array):
            self._smooth = sm
        else:
            self._smooth = mx.array(sm)
        self._validate_smooth()

        # Hadamard matrix (constant)
        self._H = walsh_hadamard_matrix(self._head_dim, dtype=mx.float32)

        # Codebooks
        n_kc = 2**self._key_bits
        n_vc = 2**self._value_bits
        seed = int(getattr(config, "seed", 42))

        missing = [
            n for n in ("key_codebook", "value_codebook") if getattr(config, n, None) is None
        ]
        if missing:
            warnings.warn(
                f"VecInferKVCache: no {' / '.join(missing)} given, so random N(0,1) "
                "codebooks are used. They are only meant for shape/wiring tests and "
                "distort real keys/values badly (nothing in the cache calibrates them). "
                "Train codebooks with veloxquant_mlx.allocators.vecinfer.train_codebook "
                "and pass them via KVCacheConfig(key_codebook=..., value_codebook=...).",
                UserWarning,
                stacklevel=2,
            )

        key_cb = getattr(config, "key_codebook", None)
        if key_cb is None:
            # Random init — only useful for shape/wiring tests; real usage
            # supplies a calibrated codebook via the factory.
            rng = mx.random.key(seed)
            key_cb = mx.random.normal(shape=(n_kc, self._key_sub_dim), key=rng).astype(mx.float32)
        elif not isinstance(key_cb, mx.array):
            key_cb = mx.array(key_cb)
        self._key_codebook = key_cb.astype(mx.float32)

        val_cb = getattr(config, "value_codebook", None)
        if val_cb is None:
            rng = mx.random.key(seed + 1)
            val_cb = mx.random.normal(shape=(n_vc, self._value_sub_dim), key=rng).astype(mx.float32)
        elif not isinstance(val_cb, mx.array):
            val_cb = mx.array(val_cb)
        self._value_codebook = val_cb.astype(mx.float32)

        # Byte accounting
        self._key_bytes_compressed = 0
        self._key_bytes_fp16 = 0
        self._value_bytes_compressed = 0
        self._value_bytes_fp16 = 0
        self._tokens_seen = 0
        self._tokens_quantized = 0

        # Resolve Metal acceleration flag.  Three-state:
        #   None  → auto-detect (silent fallback)
        #   True  → require (raise if unavailable)
        #   False → forced pure-MLX path
        requested = getattr(config, "use_metal_kernels", None)
        available = metal_available()
        if requested is True and not available:
            raise RuntimeError(
                "VecInferKVCache: use_metal_kernels=True but Metal kernels "
                "are not available on this build of mlx."
            )
        self._use_metal: bool = bool(available if requested is None else requested) and available

        # --- Phase 2: fused dequant+SDPA flag --------------------------
        # When enabled, update_and_fetch stores K/V codebook indices only
        # (no fp16 K_hat in the base cache) and exposes fused_sdpa() for
        # mlx_lm's patched dispatcher to call.  Requires power-of-2
        # head_dim with n_centroids <= 256, n_sub <= 16, head_dim <= 256.
        fused_req = getattr(config, "fused_sdpa", False)
        shape_ok = _fused_supports_shape(
            n_centroids=2**self._key_bits,
            n_sub=self._head_dim // self._key_sub_dim,
            head_dim=self._head_dim,
        )
        if fused_req is True and not (available and shape_ok):
            raise RuntimeError(
                f"VecInferKVCache: fused_sdpa=True but unsupported on this build "
                f"(metal_available={available}, shape_ok={shape_ok}, "
                f"head_dim={self._head_dim}, n_centroids={2**self._key_bits}, "
                f"n_sub={self._head_dim // self._key_sub_dim})."
            )
        self._fused_enabled: bool = bool(fused_req) and available and shape_ok

        # Opt-in: when True (and fused_sdpa is active), update_and_fetch
        # skips fp16 K_hat/V_hat materialization entirely and stores only
        # uint32 codebook indices — the actual memory reduction this class
        # was built for. Requires patch_mlx_lm_for_fused_sdpa() to be active;
        # a normal, unpatched mlx_lm.generate() call would read the sentinel
        # zero tensors this path returns and silently produce zero attention
        # output, so we check for the patch at construction time and fail
        # loudly instead of running that way by accident.
        memory_bound_req = bool(getattr(config, "fused_sdpa_memory_bound", False))
        if memory_bound_req and not self._fused_enabled:
            raise RuntimeError(
                "VecInferKVCache: fused_sdpa_memory_bound=True requires "
                "fused_sdpa=True (and a supported shape/Metal build) — "
                "the memory-bound path only exists as a variant of the "
                "fused path, it cannot run standalone."
            )
        if memory_bound_req:
            from veloxquant_mlx.metal.fused_sdpa import is_patched as _sdpa_is_patched

            if not _sdpa_is_patched():
                raise RuntimeError(
                    "VecInferKVCache: fused_sdpa_memory_bound=True but "
                    "veloxquant_mlx.metal.fused_sdpa.patch_mlx_lm_for_fused_sdpa() "
                    "has not been called. Without that patch, mlx_lm's SDPA "
                    "dispatcher never calls cache.fused_sdpa() and this cache's "
                    "update_and_fetch would return sentinel zero tensors that "
                    "get consumed as real attention input, silently producing "
                    "zero-valued generation output. Call "
                    "patch_mlx_lm_for_fused_sdpa() before building this cache."
                )
        self._memory_bound: bool = memory_bound_req

        # Index buffers for fused path, allocated at first update (so we know
        # B and H_kv) and grown geometrically.  Layout: [B, H_kv, cap, n_sub]
        # uint32.  ``fused_sdpa_max_ctx`` is an optional hard cap; None (the
        # default) means no cap.
        _cap = getattr(config, "fused_sdpa_max_ctx", None)
        self._max_ctx: int | None = None if _cap is None else int(_cap)
        self._n_sub_k: int = self._head_dim // self._key_sub_dim
        self._n_sub_v: int = self._head_dim // self._value_sub_dim
        self._stored_k_indices: mx.array | None = None
        self._stored_v_indices: mx.array | None = None
        self._stored_S_kv: int = 0
        # KV-head count the smooth factors were reconciled against (set on the
        # first update_and_fetch, when H_kv becomes known).
        self._smooth_kv_heads: int | None = None

    def _validate_smooth(self) -> None:
        """Reject smooth factors that cannot be inverted (#970).

        Keys are divided by the smooth factor on the way in and multiplied by it
        on the way out. A factor at or below ``_SMOOTH_FLOOR`` is skipped by the
        Metal kernel's divide but not its multiply, so that channel would come
        back as exactly zero, while the pure-MLX path would produce inf/NaN.
        ``calibrate_smooth_factors`` already floors its output well above this, so
        only hand-supplied factors can trip the check.
        """
        sm = self._smooth
        if sm is None:
            return
        sm32 = sm.astype(mx.float32)
        # ``not (x > floor)`` also catches NaN, which compares false.
        bad = mx.logical_not(mx.logical_and(mx.isfinite(sm32), sm32 > _SMOOTH_FLOOR))
        n_bad = int(mx.sum(bad).item())
        if n_bad:
            raise QuantizerConfigError(
                f"VecInferKVCache: smooth_factors must be finite and > {_SMOOTH_FLOOR:g}; "
                f"{n_bad} of {sm.size} entries are zero, negative, non-finite or too "
                "small, which would zero or corrupt those key channels. Use "
                "veloxquant_mlx.allocators.vecinfer.calibrate_smooth_factors, which "
                "floors its output, or clip your factors."
            )

    def _resolve_smooth_heads(self, n_kv_heads: int) -> None:
        """Make per-head smooth factors consistent between keys and queries (#969).

        The dual transform only cancels (``q~ @ k~^T == q @ k^T``) when every
        query head uses the same per-channel factor as the KV head it attends
        to. ``apply_dual_transform_keys`` averages rows whenever the row count
        differs from ``H_kv``, while ``apply_dual_transform_queries`` keeps them
        per head when they match ``H_q`` (or repeats them when they divide
        ``H_q``). A ``[H_q, D]`` smooth (e.g. calibrated on query heads under
        GQA) therefore broke the identity silently.

        Reconcile once, here, where ``H_kv`` is first known:

        * 1-D smooth, a single row, or ``H_kv`` rows: used as is.
        * ``H_q`` rows (a multiple of ``H_kv``): reduced to ``H_kv`` rows by
          averaging each query group, which is a valid per-KV-head factor.
        * anything else: rejected, since no consistent factor exists.
        """
        sm = self._smooth
        if sm is None or sm.ndim != 2 or self._smooth_kv_heads == n_kv_heads:
            return
        rows = int(sm.shape[0])
        if rows not in (1, n_kv_heads):
            if rows > n_kv_heads and rows % n_kv_heads == 0:
                n_rep = rows // n_kv_heads
                sm = mx.mean(sm.reshape(n_kv_heads, n_rep, sm.shape[-1]), axis=1)
                self._smooth = sm
            else:
                raise QuantizerConfigError(
                    f"VecInferKVCache: smooth_factors has {rows} rows but the keys have "
                    f"{n_kv_heads} KV heads. Provide a [1, D], [{n_kv_heads}, D] "
                    f"(per KV head) or a multiple-of-{n_kv_heads}-row (per query head, "
                    "GQA) smooth; any other row count cannot give matching key and "
                    "query factors."
                )
        self._smooth_kv_heads = n_kv_heads

    # ------------------------------------------------------------------
    # Quantize/dequantize dispatch — Metal fast path or pure-MLX fallback
    # ------------------------------------------------------------------
    def _quantize(self, x: mx.array, codebook: mx.array, sub_dim: int) -> mx.array:
        if self._use_metal:
            from veloxquant_mlx.metal.kernels import vecinfer_quantize_metal

            return vecinfer_quantize_metal(x, codebook, sub_dim)
        return quantize_vq(x, codebook, sub_dim)

    def _dequantize(self, indices: mx.array, codebook: mx.array) -> mx.array:
        if self._use_metal:
            from veloxquant_mlx.metal.kernels import vecinfer_dequant_metal

            return vecinfer_dequant_metal(indices, codebook)
        return dequantize_vq(indices, codebook)

    def _encode_decode_keys(self, keys: mx.array) -> tuple:
        """Fused smooth+WHT+VQ+dequant+inv-WHT+smooth in one Metal dispatch.

        Returns ``(k_hat_fp16, k_indices_uint32)``.  Falls back to the
        7-node pure-MLX pipeline when Metal is unavailable or D > 512
        (D is always a power of 2; the constructor rejects anything else).
        """
        D = keys.shape[-1]
        can_fuse = (
            self._use_metal
            and (D & (D - 1)) == 0  # power-of-2 for WHT butterfly
            and D <= 512  # threadgroup size cap
        )
        if can_fuse:
            from veloxquant_mlx.metal.kernels import vecinfer_encode_decode_metal

            k_hat_fp16, k_idx = vecinfer_encode_decode_metal(
                keys=keys,
                k_codebook=self._key_codebook,
                sub_dim=self._key_sub_dim,
                H_mat=self._H,
                smooth=self._smooth,
            )
            return k_hat_fp16.astype(keys.dtype), k_idx

        # Pure-MLX fallback path (identical to _update_and_fetch_standard)
        k32 = keys.astype(mx.float32)
        if self._smooth is not None:
            k_tilde = apply_dual_transform_keys(k32, self._smooth, self._H)
        else:
            k_tilde = k32 @ self._H
        k_idx = self._quantize(k_tilde, self._key_codebook, self._key_sub_dim)
        k_hat_tilde = self._dequantize(k_idx, self._key_codebook)
        k_hat = k_hat_tilde @ self._H.T
        if self._smooth is not None:
            sm = self._smooth
            if sm.ndim == 2 and k_hat.ndim >= 4 and k_hat.shape[-3] == sm.shape[0]:
                sm_b = sm[:, None, :].astype(mx.float32)
            elif sm.ndim == 2:
                sm_b = mx.mean(sm, axis=0).astype(mx.float32)
            else:
                sm_b = sm.astype(mx.float32)
            k_hat = k_hat * sm_b
        return k_hat.astype(keys.dtype), k_idx

    def _encode_decode_values(self, values: mx.array) -> tuple:
        """Fused VQ+dequant for values in one Metal dispatch.

        Returns ``(v_hat_fp16, v_indices_uint32)``.
        """
        D = values.shape[-1]
        can_fuse = self._use_metal and D <= 512
        if can_fuse:
            from veloxquant_mlx.metal.kernels import vecinfer_encode_decode_simple_metal

            v_hat_fp16, v_idx = vecinfer_encode_decode_simple_metal(
                values=values,
                v_codebook=self._value_codebook,
                sub_dim=self._value_sub_dim,
            )
            return v_hat_fp16.astype(values.dtype), v_idx.astype(mx.int32)

        # Pure-MLX fallback
        v32 = values.astype(mx.float32)
        v_idx = self._quantize(v32, self._value_codebook, self._value_sub_dim)
        v_hat = self._dequantize(v_idx, self._value_codebook)
        return v_hat.astype(values.dtype), v_idx

    # ------------------------------------------------------------------
    # mlx_lm protocol
    # ------------------------------------------------------------------
    def update_and_fetch(self, keys, values):
        """Apply smooth-scale + Hadamard rotation to keys, product-VQ-quantize K/V, and dequantize for downstream SDPA (or stash indices only when memory-bound fused mode is active)."""
        # Three paths:
        #   fused_sdpa=False               -> standard dequant-only path.
        #   fused_sdpa=True, memory_bound=False (default) -> standard path
        #       PLUS an index stash, so cache.fused_sdpa() is *available*
        #       but nothing forces mlx_lm to call it. Kept for backward
        #       compatibility: profiling on Llama-3.1-8B showed the fused
        #       kernel is slower per-call than reusing an already-
        #       materialized K_hat buffer once every step goes through
        #       update_and_fetch anyway, so the default optimizes for
        #       throughput and pays the full fp16 K_hat/V_hat memory cost.
        #   fused_sdpa=True, memory_bound=True -> _update_and_fetch_fused:
        #       never materializes K_hat/V_hat at all. This is strictly a
        #       memory/throughput tradeoff, not a free win — it requires
        #       patch_mlx_lm_for_fused_sdpa() to be active (mlx_lm.generate()
        #       must be run with the patched SDPA dispatcher; see
        #       fused_sdpa.py), and per-call fused-kernel overhead is not
        #       amortized the way the standard path's dequant is. Opt into
        #       this only when the live K_hat/V_hat fp16 buffer is the
        #       actual bottleneck (long-context, memory-constrained decode),
        #       not as a default speed optimization.
        self._resolve_smooth_heads(int(keys.shape[1]))
        if self._fused_enabled:
            if self._memory_bound:
                return self._update_and_fetch_fused(keys, values)
            return self._update_and_fetch_standard_and_stash(keys, values)
        return self._update_and_fetch_standard(keys, values)

    def _ensure_index_capacity(self, B: int, H: int, S: int) -> None:
        """Make the index buffers hold ``_stored_S_kv + S`` tokens, growing geometrically up to the optional cap."""
        needed = self._stored_S_kv + S
        if self._max_ctx is not None and needed > self._max_ctx:
            raise RuntimeError(
                f"VecInferKVCache: context length {needed} exceeded "
                f"fused_sdpa_max_ctx={self._max_ctx}.  Raise or unset "
                "KVCacheConfig.fused_sdpa_max_ctx."
            )
        if self._stored_k_indices is None:
            cap = max(needed, 256)
            if self._max_ctx is not None:
                cap = min(cap, self._max_ctx)
            self._stored_k_indices = mx.zeros((B, H, cap, self._n_sub_k), dtype=mx.uint32)
            self._stored_v_indices = mx.zeros((B, H, cap, self._n_sub_v), dtype=mx.uint32)
            return
        cur = self._stored_k_indices.shape[2]
        if needed <= cur:
            return
        cap = max(needed, 2 * cur)
        if self._max_ctx is not None:
            cap = min(cap, self._max_ctx)
        extra = cap - cur
        self._stored_k_indices = mx.concatenate(
            [self._stored_k_indices, mx.zeros((B, H, extra, self._n_sub_k), dtype=mx.uint32)],
            axis=2,
        )
        self._stored_v_indices = mx.concatenate(
            [self._stored_v_indices, mx.zeros((B, H, extra, self._n_sub_v), dtype=mx.uint32)],
            axis=2,
        )

    def _update_and_fetch_standard_and_stash(self, keys, values):
        """Run the standard dequant path AND stash indices for fused_sdpa().

        Used when fused_sdpa=True.  We never bypass the standard path —
        the K_hat fp16 buffer in the parent class is what mlx_lm's SDPA
        actually consumes during decode and it beats our fused kernel on
        already-materialized K_hat.  The index stash is kept so that
        ``cache.fused_sdpa(q)`` can still be called manually (useful for
        memory-bound long-context inference where you'd configure mlx_lm
        to skip the K_hat cache entirely).
        """
        B, H, S, D = keys.shape

        # Fused Metal encode+decode — 1 dispatch, returns both k_hat and indices
        k_dequant, k_idx = self._encode_decode_keys(keys)
        v_hat, v_idx = self._encode_decode_values(values)

        # Also stash indices so decode steps can use the fused path
        self._ensure_index_capacity(B, H, S)
        new_end = self._stored_S_kv + S
        self._stored_k_indices[:, :, self._stored_S_kv : new_end, :] = k_idx.astype(mx.uint32)
        self._stored_v_indices[:, :, self._stored_S_kv : new_end, :] = v_idx.astype(mx.uint32)
        self._stored_S_kv = new_end

        self._account_bytes(B, H, S, D)
        # Parent's update_and_fetch advances self.offset AND populates
        # self.keys/self.values.  Both are needed for prefill SDPA.
        return _MLXKVCache.update_and_fetch(self, k_dequant, v_hat)

    # ------------------------------------------------------------------
    # Standard path: dequant K_hat → fp16 base cache (current 0.5.x behavior)
    # ------------------------------------------------------------------
    def _update_and_fetch_standard(self, keys, values):
        B, H, S, D = keys.shape
        # Fused Metal encode+decode: 1 dispatch instead of 7 MLX graph nodes
        k_dequant, _ = self._encode_decode_keys(keys)
        v_hat, _ = self._encode_decode_values(values)
        self._account_bytes(B, H, S, D)
        return super().update_and_fetch(k_dequant, v_hat)

    # ------------------------------------------------------------------
    # Fused path: write indices into pre-allocated ring buffer, advance
    # self.offset manually so mlx_lm's RoPE keeps working, and return
    # sentinel-shaped zero tensors that the patched SDPA dispatcher
    # ignores (it reads via cache.fused_sdpa(q, ...) instead).
    # ------------------------------------------------------------------
    def _update_and_fetch_fused(self, keys, values):
        B, H, S, D = keys.shape
        kdtype = keys.dtype
        vdtype = values.dtype

        # Quantize keys in transformed space — no dequant, no inverse
        k32 = keys.astype(mx.float32)
        if self._smooth is not None:
            k_tilde = apply_dual_transform_keys(k32, self._smooth, self._H)
        else:
            k_tilde = k32 @ self._H
        k_idx = self._quantize(k_tilde, self._key_codebook, self._key_sub_dim)

        # Quantize values (no transform needed)
        v32 = values.astype(mx.float32)
        v_idx = self._quantize(v32, self._value_codebook, self._value_sub_dim)

        self._ensure_index_capacity(B, H, S)

        # Slice-write into the pre-allocated buffer.  MLX supports
        # in-place slice assignment on arrays.
        new_end = self._stored_S_kv + S
        self._stored_k_indices[:, :, self._stored_S_kv : new_end, :] = k_idx.astype(mx.uint32)
        self._stored_v_indices[:, :, self._stored_S_kv : new_end, :] = v_idx.astype(mx.uint32)
        self._stored_S_kv = new_end

        # Advance offset so mlx_lm's RoPE (rope(q, offset=cache.offset))
        # sees the correct sequence position on the next step.
        self.offset += S

        # Byte accounting
        self._account_bytes(B, H, S, D)

        # Sentinel return values.  The patched SDPA dispatcher routes to
        # cache.fused_sdpa(q, ...) and never reads these tensors.  We use
        # zeros as placeholders only: the patched dispatcher must dispatch
        # compressed attention or reject unsupported masks/sinks (#612),
        # never fall back to ordinary attention over these tensors. The
        # construction-time guard requires the patch to be active.
        sentinel_k = mx.zeros((B, H, self._stored_S_kv, D), dtype=kdtype)
        sentinel_v = mx.zeros((B, H, self._stored_S_kv, D), dtype=vdtype)
        return sentinel_k, sentinel_v

    # ------------------------------------------------------------------
    # Parent-class overrides for fused mode.  When fused is enabled the
    # parent's `keys` / `values` buffers stay None; mlx_lm code that
    # introspects the cache (state property, eval barriers, empty(),
    # nbytes) would crash on the missing buffers.  These overrides
    # surface the index ring buffer as the cache's "state" instead.
    # When fused is disabled they fall back to parent behavior.
    # ------------------------------------------------------------------
    @property
    def state(self):  # type: ignore[override]
        """Standard mode: parent fp16 state. Stash mode (fused_sdpa without memory_bound): parent fp16 state followed by the (key_indices, value_indices) buffers. Memory-bound mode: the live rows of (key_indices, value_indices) only, since no fp16 K_hat/V_hat is materialized."""
        if not self._fused_enabled:
            return super().state
        if not self._memory_bound:
            # Stash mode keeps the parent's fp16 K_hat/V_hat as the source of
            # truth for SDPA; the index buffers ride along so fused_sdpa()
            # keeps working after a restore. Saving only the indices (the
            # memory-bound layout) dropped the fp16 buffers and restored a
            # cache whose prefix was all zeros (#968).
            parent = get_mlx_kvcache_state(_MLXKVCache, self)
            if self._stored_k_indices is None:
                return parent
            return (*parent, self._stored_k_indices, self._stored_v_indices)
        if self._stored_k_indices is None:
            empty_k = mx.zeros((1, 1, 0, self._n_sub_k), dtype=mx.uint32)
            empty_v = mx.zeros((1, 1, 0, self._n_sub_v), dtype=mx.uint32)
            return empty_k, empty_v
        # Return only the live rows. mlx_lm's save_prompt_cache stores the state
        # arrays alone (no meta_state), so the array length is the only place the
        # live token count can travel. Returning the whole pre-allocated buffer
        # made the setter read the capacity as the length (#967). The slice is a
        # view (fused_sdpa slices the same way), so the per-token ``mx.eval`` of
        # the state still evaluates the one underlying buffer.
        n = self._stored_S_kv
        return (
            self._stored_k_indices[:, :, :n, :],
            self._stored_v_indices[:, :, :n, :],
        )

    @state.setter
    def state(self, v):  # type: ignore[override]
        """Restore standard-mode fp16 state, stash-mode fp16 state plus index buffers, or memory-bound (key_indices, value_indices) whose length is the live token count, and resync offset."""
        if not self._fused_enabled:
            # Reuse parent setter
            _MLXKVCache.state.fset(self, v)  # type: ignore[union-attr]
            return
        if not self._memory_bound:
            v = tuple(v)
            n_parent = len(get_mlx_kvcache_state(_MLXKVCache, self))
            set_mlx_kvcache_state(_MLXKVCache, self, v[:n_parent])
            if len(v) == n_parent + 2:
                self._stored_k_indices, self._stored_v_indices = v[n_parent:]
                self._stored_S_kv = int(self.offset)
            else:
                # fp16 state only (e.g. saved before any tokens, or by an
                # older version): the index stash is gone, so fused_sdpa()
                # must not read stale buffers.
                self._stored_k_indices = None
                self._stored_v_indices = None
                self._stored_S_kv = 0
            return
        # In fused mode, restore from an (k_indices, v_indices) pair.
        k, val = v
        n = int(k.shape[2])
        if n == 0:
            # An empty cache saves placeholder (1, 1, 0, n_sub) arrays; keep
            # none of them so the first update allocates with the real B and H.
            self._stored_k_indices = None
            self._stored_v_indices = None
        else:
            # ``state`` returns exactly the live rows, so the length is the
            # token count. Capacity regrows geometrically on the next update.
            self._stored_k_indices = k
            self._stored_v_indices = val
        self._stored_S_kv = n
        self.offset = n

    def empty(self) -> bool:  # type: ignore[override]
        """Whether the cache holds no tokens yet (checks the index ring buffer in memory-bound mode, the parent fp16 buffer otherwise)."""
        if not self._fused_enabled or not self._memory_bound:
            return super().empty()
        return self._stored_k_indices is None or self._stored_S_kv == 0

    def trim(self, n: int) -> int:
        """Drop the last ``n`` tokens, keeping every parallel buffer in step.

        The inherited ``trim`` only lowers ``offset``.  In fused mode the index
        ring buffers are advanced by ``_stored_S_kv`` instead, so left alone
        they keep the trimmed tokens: the next token is written ``n`` slots
        past ``offset`` and ``fused_sdpa`` attends over the stale tail.  The
        byte accounting is scaled back with the token count (an estimate: it
        is tracked per call, not per token).
        """
        old_offset = self.offset
        trimmed = super().trim(n)
        if not trimmed:
            return trimmed
        self._stored_S_kv = min(self._stored_S_kv, self.offset)
        keep = self.offset / old_offset
        self._key_bytes_compressed = int(self._key_bytes_compressed * keep)
        self._value_bytes_compressed = int(self._value_bytes_compressed * keep)
        self._key_bytes_fp16 = int(self._key_bytes_fp16 * keep)
        self._value_bytes_fp16 = int(self._value_bytes_fp16 * keep)
        self._tokens_seen = int(self._tokens_seen * keep)
        self._tokens_quantized = int(self._tokens_quantized * keep)
        return trimmed

    def size(self) -> int:  # type: ignore[override]
        """Number of tokens currently stored."""
        # Both standard and fused tracks self.offset; just defer to it.
        return self.offset

    @property
    def nbytes(self) -> int:  # type: ignore[override]
        """Bytes actually held: the parent fp16 K_hat/V_hat buffers plus, in fused mode, the pre-allocated uint32 index buffers (stash mode holds both, so it uses more memory than plain fp16)."""
        total = super().nbytes
        if self._fused_enabled and self._stored_k_indices is not None:
            total += self._stored_k_indices.nbytes + self._stored_v_indices.nbytes
        return total

    def _account_bytes(self, B: int, H: int, S: int, D: int) -> None:
        k_bits_per_tok = (D // self._key_sub_dim) * self._key_bits
        v_bits_per_tok = (D // self._value_sub_dim) * self._value_bits
        k_bytes_per_tok = math.ceil(k_bits_per_tok / 8) * H * B
        v_bytes_per_tok = math.ceil(v_bits_per_tok / 8) * H * B
        self._key_bytes_compressed += k_bytes_per_tok * S
        self._value_bytes_compressed += v_bytes_per_tok * S
        self._key_bytes_fp16 += H * B * S * D * 2
        self._value_bytes_fp16 += H * B * S * D * 2
        self._tokens_seen += S
        self._tokens_quantized += S

    # ------------------------------------------------------------------
    # Phase 2: fused dequant+SDPA path — invoked by mlx_lm's patched
    # scaled_dot_product_attention when this cache is in use.
    # ------------------------------------------------------------------
    def fused_sdpa(
        self,
        q: mx.array,
        scale: float,
        *,
        causal: bool = True,
        sliding_window: int = 0,
    ) -> mx.array:
        """Compute attention directly from compressed K/V indices.

        Args:
            q: ``[B, H_q, S_q, D]`` uncompressed queries — not yet smooth
                or Hadamard transformed.  This method applies the dual
                transform internally so callers (mlx_lm SDPA dispatcher)
                pass exactly the same tensor they'd pass to standard SDPA.
            scale: Attention scale (typically ``1/sqrt(D)``).
            causal: Apply causal mask.
            sliding_window: If > 0, sliding-window attention with the
                given window width.

        Returns:
            ``[B, H_q, S_q, D]`` attention output in the dtype of ``q``.
        """
        if not self._fused_enabled:
            raise RuntimeError(
                "VecInferKVCache.fused_sdpa called but fused_sdpa was not "
                "enabled via KVCacheConfig.fused_sdpa=True."
            )
        if self._stored_k_indices is None or self._stored_S_kv == 0:
            raise RuntimeError(
                "VecInferKVCache.fused_sdpa called before any tokens were "
                "cached via update_and_fetch."
            )

        # Slice the live portion of the pre-allocated ring buffer.
        # MLX slices are views — no copy.
        live_k = self._stored_k_indices[:, :, : self._stored_S_kv, :]
        live_v = self._stored_v_indices[:, :, : self._stored_S_kv, :]

        # Transform q in fp32 (matches what the Hadamard math assumes)
        q_tilde = apply_dual_transform_queries(
            q.astype(mx.float32),
            self._smooth
            if self._smooth is not None
            else mx.ones((self._head_dim,), dtype=mx.float32),
            self._H,
        )

        # Lazy import — keeps cold-start cost off the package import path
        from veloxquant_mlx.metal.fused_sdpa import metal_fused_sdpa

        return metal_fused_sdpa(
            q_tilde=q_tilde,
            k_indices=live_k,
            k_codebook=self._key_codebook,
            v_indices=live_v,
            v_codebook=self._value_codebook,
            scale=float(scale),
            causal=causal,
            sliding_window=int(sliding_window or 0),
            out_dtype=q.dtype,
        )

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    @property
    def compressed_key_bytes(self) -> int:
        """Estimated packed bytes for the compressed key cache (product-VQ codes at ``bits`` each, all heads/batches; excludes codebook). Not what is held in memory: see ``nbytes``."""
        return self._key_bytes_compressed

    @property
    def fp16_key_bytes(self) -> int:
        """Hypothetical fp16 key cost if nothing were compressed."""
        return self._key_bytes_fp16

    @property
    def compressed_value_bytes(self) -> int:
        """Estimated packed bytes for the compressed value cache (product-VQ codes at ``bits`` each, all heads/batches; excludes codebook). Not what is held in memory: see ``nbytes``."""
        return self._value_bytes_compressed

    @property
    def fp16_value_bytes(self) -> int:
        """Hypothetical fp16 value cost if nothing were compressed."""
        return self._value_bytes_fp16

    @property
    def codebook_bytes(self) -> int:
        """Static codebook overhead in bytes (fp16 storage)."""
        kb = (2**self._key_bits) * self._key_sub_dim * 2
        vb = (2**self._value_bits) * self._value_sub_dim * 2
        return kb + vb

    @property
    def assigned_avg_bits(self) -> float:
        """Effective bits/element averaged over keys and values.

        Excludes codebook overhead (amortized across many tokens); for an
        end-to-end byte ratio use compressed_*_bytes / fp16_*_bytes.
        """
        k_bits = (self._head_dim // self._key_sub_dim) * self._key_bits / self._head_dim
        v_bits = (self._head_dim // self._value_sub_dim) * self._value_bits / self._head_dim
        return (k_bits + v_bits) / 2.0

    # Without this, VecInferKVCache inherits the base mlx_lm KVCache.merge()
    # classmethod unchanged, so hasattr(cache, "merge") is True and mlx_lm
    # treats this cache as batchable. mlx_lm.server's BatchGenerator calls
    # mlx_lm.generate._merge_caches on every request's fresh cache (even a
    # single non-concurrent one) when constructing a PromptProcessingBatch;
    # for a fresh/empty cache this hits BatchKVCache.merge's max_length==0
    # early-return, silently substituting a plain BatchKVCache with no VQ
    # compression and no error. The dual-transform + codebook quantization
    # this class exists for then never runs, while the server still reports
    # method="vecinfer". See VeloxQuant-MLX#358; found verifying
    # VeloxQuant-Studio issue #33 (17th occurrence).
    merge = property(
        lambda self: (_ for _ in ()).throw(
            AttributeError("VecInferKVCache does not support merge() — see VeloxQuant-MLX#358")
        )
    )


__all__ = ["VecInferKVCache"]
