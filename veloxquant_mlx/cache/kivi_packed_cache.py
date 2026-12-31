"""KIVI with genuinely packed storage (opt-in: ``kivi_packed_storage=True``).

:class:`KIVIKVCache` rounds aged-out tokens and writes them straight back into
the fp16 buffer, so it simulates KIVI's quantization error without saving any
memory.  :class:`KIVIPackedKVCache` keeps the same quantizer, grouping axes and
frontier, but **stores** the aged-out region as bit-packed codes:

* keys: per-channel groups of ``group_size`` tokens, ``uint32`` words of
  ``b``-bit codes plus one (min, max) pair per group;
* values: per-token groups of ``group_size`` channels, likewise;
* the fp16 residual tail, in its own buffer.

**Output is bit-identical to** :class:`KIVIKVCache`.  Each group stores its
min and max in the input's own dtype.  Both are values of the input, so they
are exact, and the scale recomputed from them in fp32 equals the one used to
quantize.  (Storing a rounded fp16 *scale* instead would change the output.)
The metadata costs the same 32 bits per fp16 group that
:class:`KIVIKVCache`'s accounting assumes.

**What this does and does not save.**  Resident cache memory shrinks.  Each
``update_and_fetch`` still expands the quantized region back to a full K/V
array for mlx_lm's standard attention, so the layer being attended needs that
memory transiently, and every call pays a dequantization pass over the whole
history.  Expect slower decode than :class:`KIVIKVCache`; measure with
``benchmark_scripts/benchmark_kivi_packed.py``.  Prefill semantics are
unchanged (attention sees rounded values for aged-out rows).

The dequantization uses a fused Metal kernel when available
(``use_metal_kernels``, same three states as :class:`KIVIKVCache`), with a
pure-MLX fallback that produces the same bits.  Packing is pure MLX.

Limitations: not batchable (``mlx_lm.server`` serves it sequentially), no
``to_quantized``, and ``b`` in 3/5/6/7 wastes the unused high bits of each
word, so real bytes are above the tight-packing estimate.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import mlx.core as mx

from veloxquant_mlx.cache.kivi_cache import KIVIKVCache
from veloxquant_mlx.cache.turboquant_rvq_cache import _pack_indices
from veloxquant_mlx.core.exceptions import QuantizerConfigError
from veloxquant_mlx.metal.kernels import kivi_packed_decode


def _quantize(xg: Any, bits: int, levels: int, eps: float) -> tuple[Any, Any, Any]:
    """Quantize groups laid out on the last axis.

    Arithmetic mirrors ``KIVIKVCache._quant_dequant_along`` step for step.
    Returns ``(packed_words, group_min, group_max)``; min/max keep ``xg``'s
    dtype and drop the group axis.
    """
    x32 = xg.astype(mx.float32)
    gmin = mx.min(x32, axis=-1, keepdims=True)
    gmax = mx.max(x32, axis=-1, keepdims=True)
    scale = mx.maximum((gmax - gmin) / levels, eps)
    codes = mx.clip(mx.round((x32 - gmin) / scale), 0, levels)
    words = _pack_indices(codes.astype(mx.uint32), bits)
    return words, gmin[..., 0].astype(xg.dtype), gmax[..., 0].astype(xg.dtype)


# Compiled so the unpack/convert/rescale chain fuses instead of materializing a
# full-history intermediate per op.  shapeless: the history grows every call.
@partial(mx.compile, shapeless=True)
def _dequantize(
    words: Any, gmin: Any, gmax: Any, shifts: Any, mask: Any, levels: Any, eps: Any
) -> Any:
    """Inverse of :func:`_quantize` in fp32: ``[..., w]`` words ->
    ``[..., w * per_word]`` values (the caller drops any padding slots)."""
    codes = ((words[..., None] >> shifts) & mask).astype(mx.float32).flatten(-2)
    lo = gmin.astype(mx.float32)[..., None]
    scale = mx.maximum((gmax.astype(mx.float32)[..., None] - lo) / levels, eps)
    return codes * scale + lo


class KIVIPackedKVCache(KIVIKVCache):
    """:class:`KIVIKVCache` with the quantized region stored packed.

    See the module docstring.  Select it with
    ``KVCacheConfig(method="kivi", kivi_packed_storage=True)``.
    """

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        if not 1 <= self._b <= 8:
            raise QuantizerConfigError(
                f"KIVIPackedKVCache: bit_width_inlier={self._b} must be in [1, 8]."
            )
        # Quantized region, absolute positions [0, _n_quantized).
        self._k_words: Any = None  # [B, H, G, D, wk] uint32
        self._k_min: Any = None  # [B, H, G, D]
        self._k_max: Any = None
        self._v_words: Any = None  # [B, H, n_q, ng, wv] uint32
        self._v_min: Any = None  # [B, H, n_q, ng]
        self._v_max: Any = None
        # fp16 residual, absolute positions [_n_quantized, offset).
        self._k_tail: Any = None
        self._v_tail: Any = None

    # ------------------------------------------------------------------
    # Packing
    # ------------------------------------------------------------------
    def _pack_keys(self, x: Any) -> tuple[Any, Any, Any]:
        """``[B,H,m*g,D]`` -> per-channel groups along the token axis."""
        B, H, S, D = x.shape
        gs = self._group_size
        xg = x.reshape(B, H, S // gs, gs, D).transpose(0, 1, 2, 4, 3)  # [B,H,m,D,g]
        return _quantize(xg, self._b, self._levels, self._eps)

    def _pack_values(self, x: Any) -> tuple[Any, Any, Any]:
        """``[B,H,S,D]`` -> per-token groups along the channel axis."""
        B, H, S, D = x.shape
        gs = self._group_size
        ng = (D + gs - 1) // gs
        pad = ng * gs - D
        if pad:  # replicate the last channel, as the unpacked cache does
            x = mx.concatenate([x, mx.broadcast_to(x[..., -1:], (B, H, S, pad))], axis=-1)
        return _quantize(x.reshape(B, H, S, ng, gs), self._b, self._levels, self._eps)

    def _unpack(self, words: Any, gmin: Any, gmax: Any) -> Any:
        """``[B,H,a,b,w]`` words -> ``[B,H,a,b,group_size]`` in ``gmin``'s dtype."""
        shifts = mx.arange(32 // self._b, dtype=mx.uint32) * self._b
        out = _dequantize(
            words,
            gmin,
            gmax,
            shifts,
            mx.array(self._levels, dtype=mx.uint32),
            mx.array(self._levels, dtype=mx.float32),
            mx.array(self._eps, dtype=mx.float32),
        )
        return out[..., : self._group_size].astype(gmin.dtype)

    def _unpack_keys(self, lo: int, hi: int) -> Any:
        """Reconstructed keys for token groups ``[lo, hi)`` as ``[B,H,n,D]``."""
        x = self._unpack(
            self._k_words[:, :, lo:hi], self._k_min[:, :, lo:hi], self._k_max[:, :, lo:hi]
        )  # [B,H,m,D,g]
        B, H, m, D, gs = x.shape
        return x.transpose(0, 1, 2, 4, 3).reshape(B, H, m * gs, D)

    def _unpack_values(self, lo: int, hi: int) -> Any:
        """Reconstructed values for tokens ``[lo, hi)`` as ``[B,H,n,D]``."""
        x = self._unpack(
            self._v_words[:, :, lo:hi], self._v_min[:, :, lo:hi], self._v_max[:, :, lo:hi]
        )  # [B,H,n,ng,g]
        B, H, n, ng, gs = x.shape
        return x.reshape(B, H, n, ng * gs)[..., : self._shape_bhd[2]]

    @staticmethod
    def _append(old: Any, new: Any) -> Any:
        return new if old is None else mx.concatenate([old, new], axis=2)

    @staticmethod
    def _detach(x: Any) -> Any:
        """A copy that does not keep ``x``'s parent buffer alive.

        A slice is a view: storing it would pin the whole block it came from.
        Subtracting zero forces a new buffer and leaves every value (including
        the sign of -0.0) unchanged.
        """
        return mx.subtract(x, mx.zeros((), dtype=x.dtype))

    def _flush(self, n: int) -> None:
        """Move the oldest ``n`` tail tokens into the packed region."""
        k_new = self._pack_keys(self._k_tail[:, :, :n])
        v_new = self._pack_values(self._v_tail[:, :, :n])
        self._k_words, self._k_min, self._k_max = (
            self._append(old, new)
            for old, new in zip((self._k_words, self._k_min, self._k_max), k_new, strict=True)
        )
        self._v_words, self._v_min, self._v_max = (
            self._append(old, new)
            for old, new in zip((self._v_words, self._v_min, self._v_max), v_new, strict=True)
        )
        self._k_tail = self._detach(self._k_tail[:, :, n:])
        self._v_tail = self._detach(self._v_tail[:, :, n:])

    # ------------------------------------------------------------------
    # mlx_lm protocol
    # ------------------------------------------------------------------
    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        """Append, pack whatever aged out of the residual window, and return
        the full reconstructed K/V (bit-identical to :class:`KIVIKVCache`)."""
        B, H, _, D = keys.shape
        self._shape_bhd = (B, H, D)
        if self._k_tail is None:
            self._k_tail, self._v_tail = self._detach(keys), self._detach(values)
        else:
            self._k_tail = self._append(self._k_tail, keys)
            self._v_tail = self._append(self._v_tail, values)
        self.offset += keys.shape[2]

        new_boundary = self._quantization_boundary()
        n_quant_now = new_boundary - self._n_quantized
        if n_quant_now > 0:
            self._flush(n_quant_now)
            self._n_quantized = new_boundary
        return self.keys_and_values()

    def keys_and_values(self) -> tuple[Any, Any]:
        nq = self._n_quantized
        if nq == 0:
            return self._k_tail, self._v_tail
        # The kernel needs a non-empty tail (empty only when residual_length=0).
        if self._use_metal and self._k_tail.shape[2]:
            try:
                return self._decode_metal()
            except Exception:
                # Same policy as KIVIKVCache: degrade to MLX, and latch it off.
                self._use_metal = False
        k = mx.concatenate([self._unpack_keys(0, nq // self._group_size), self._k_tail], axis=2)
        v = mx.concatenate([self._unpack_values(0, nq), self._v_tail], axis=2)
        return k, v

    def _decode_metal(self) -> tuple[Any, Any]:
        """Both full tensors, each rebuilt in one fused kernel pass."""
        gs, bits, eps = self._group_size, self._b, self._eps
        k = kivi_packed_decode(
            self._k_words, self._k_min, self._k_max, self._k_tail, True, gs, bits, eps
        )
        v = kivi_packed_decode(
            self._v_words, self._v_min, self._v_max, self._v_tail, False, gs, bits, eps
        )
        return k, v

    def trim(self, n: int) -> int:
        """Drop the last ``n`` tokens.

        As in :class:`KIVIKVCache`, the frontier snaps down to a group multiple.
        Rows between the new frontier and the new end move back to the tail
        holding their already-rounded values.
        """
        n = max(0, min(self.offset, n))
        if not n:
            return 0
        old_nq = self._n_quantized
        self.offset -= n
        n_rolled = self._rollback_frontier(self.offset)
        new_nq = self._n_quantized
        k_tail, v_tail = self._k_tail, self._v_tail
        if n_rolled:
            gs = self._group_size
            k_back = self._unpack_keys(new_nq // gs, old_nq // gs)
            v_back = self._unpack_values(new_nq, old_nq)
            k_tail = mx.concatenate([k_back, k_tail], axis=2)
            v_tail = mx.concatenate([v_back, v_tail], axis=2)
            if new_nq:
                g_keep = new_nq // gs
                self._k_words, self._k_min, self._k_max = (
                    self._detach(a[:, :, :g_keep])
                    for a in (self._k_words, self._k_min, self._k_max)
                )
                self._v_words, self._v_min, self._v_max = (
                    self._detach(a[:, :, :new_nq])
                    for a in (self._v_words, self._v_min, self._v_max)
                )
            else:
                self._k_words = self._k_min = self._k_max = None
                self._v_words = self._v_min = self._v_max = None
        keep = self.offset - new_nq
        self._k_tail = self._detach(k_tail[:, :, :keep])
        self._v_tail = self._detach(v_tail[:, :, :keep])
        return n

    def _get_key_scales(self) -> Any:
        """Derive per-group key step sizes ``Δ`` directly from packed min/max."""
        if self._k_min is None or self._k_max is None:
            return None
        return (self._k_max.astype(mx.float32) - self._k_min.astype(mx.float32)) / self._levels

    def empty(self) -> bool:
        return self._k_tail is None

    _STATE_FIELDS = (
        "_k_words",
        "_k_min",
        "_k_max",
        "_v_words",
        "_v_min",
        "_v_max",
        "_k_tail",
        "_v_tail",
    )

    @property
    def state(self) -> Any:
        """The stored arrays.  mlx_lm evaluates this between prefill chunks.

        Use :func:`veloxquant_mlx.save_prompt_cache` to save to disk: like every
        VeloxQuant cache, this state alone cannot rebuild an instance.
        """
        return tuple(getattr(self, f) for f in self._STATE_FIELDS)

    @state.setter
    def state(self, v: Any) -> None:
        for name, value in zip(self._STATE_FIELDS, v, strict=True):
            setattr(self, name, value)
        self._n_quantized = (
            int(self._k_min.shape[2]) * self._group_size if self._k_min is not None else 0
        )
        tail_len = int(self._k_tail.shape[2]) if self._k_tail is not None else 0
        self.offset = self._n_quantized + tail_len
        ref = self._k_tail if self._k_tail is not None else self._k_min
        if ref is not None:
            self._shape_bhd = (int(ref.shape[0]), int(ref.shape[1]), int(ref.shape[3]))

    # Batching and mlx_lm's own re-quantization both read the fp16
    # ``keys``/``values`` this cache does not have.  Raising AttributeError
    # makes ``hasattr`` False, so mlx_lm.server serves requests sequentially
    # and ``kv_bits`` leaves the cache alone.
    @property
    def merge(self) -> Any:
        raise AttributeError("KIVIPackedKVCache does not support batching")

    @property
    def to_quantized(self) -> Any:
        raise AttributeError("KIVIPackedKVCache is already quantized")

    # ------------------------------------------------------------------
    # Reporting: real stored bytes, not estimates
    # ------------------------------------------------------------------
    @staticmethod
    def _size(*arrays: Any) -> int:
        return sum(a.nbytes for a in arrays if a is not None)

    @property
    def nbytes(self) -> int:
        return self._size(*self.state)

    @property
    def compressed_key_bytes(self) -> int:
        """Bytes of the packed key codes and group min/max (quantized region)."""
        return self._size(self._k_words, self._k_min, self._k_max)

    @property
    def compressed_value_bytes(self) -> int:
        """Bytes of the packed value codes and group min/max (quantized region)."""
        return self._size(self._v_words, self._v_min, self._v_max)

    @property
    def residual_fp16_bytes(self) -> int:
        """Bytes of the unquantized tail (keys + values)."""
        return self._size(self._k_tail, self._v_tail)

    def _full_precision_bytes(self) -> int:
        B, H, D = self._shape_bhd
        return B * H * self.offset * D * 2

    @property
    def fp16_key_bytes(self) -> int:
        return self._full_precision_bytes()

    @property
    def fp16_value_bytes(self) -> int:
        return self._full_precision_bytes()

    @property
    def effective_compression_ratio(self) -> float:
        """fp16 K+V bytes over the bytes this cache actually stores."""
        stored = self.nbytes
        return 2 * self._full_precision_bytes() / stored if stored else 1.0


__all__ = ["KIVIPackedKVCache"]
