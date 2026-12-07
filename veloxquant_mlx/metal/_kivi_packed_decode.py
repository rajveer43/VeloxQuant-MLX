"""Fused decode for :class:`~veloxquant_mlx.cache.kivi_packed_cache.KIVIPackedKVCache`.

The packed cache rebuilds the full K/V history on every fetch.  In pure MLX
that is unpack -> mask -> convert -> rescale -> transpose -> concatenate, each
step a history-sized intermediate.  This kernel writes the final
``[BH, S, D]`` tensor in one pass.  Output is bit-identical to the MLX path.

Public API:
  - :func:`kivi_packed_decode`
"""

from __future__ import annotations

import mlx.core as mx

from veloxquant_mlx.metal._kernel_utils import KernelCache, read_kernel_source

_THREADGROUP = 256

_MLX_TO_METAL_DTYPE = {
    mx.float16: "half",
    mx.float32: "float",
    mx.bfloat16: "bfloat16_t",
}

_SRC = read_kernel_source(__file__, "kivi_packed_decode.metal")
_cache = KernelCache()


def _kernel(per_channel: bool, group_size: int, bits: int, eps: float, head_dim: int, dtype: str):
    """Compile once per configuration; never keyed on the sequence length,
    which grows every step."""
    key = (per_channel, group_size, bits, eps, head_dim, dtype)

    def _build():
        per_word = 32 // bits
        words = (group_size + per_word - 1) // per_word
        header = (
            f"#define KEY_AXIS {int(per_channel)}\n"
            f"#define GS {group_size}u\n"
            f"#define BITS {bits}u\n"
            f"#define PER_WORD {per_word}u\n"
            f"#define W {words}u\n"
            f"#define LEVELS {(1 << bits) - 1}\n"
            f"#define EPS {eps!r}f\n"
            f"#define DHEAD {head_dim}u\n"
            f"#define NGD {(head_dim + group_size - 1) // group_size}u\n"
            f"#define T {dtype}\n"
        )
        return mx.fast.metal_kernel(
            name=f"kivi_packed_decode_{'k' if per_channel else 'v'}"
            f"_g{group_size}_b{bits}_d{head_dim}",
            input_names=["words", "lo", "hi", "tail"],
            output_names=["out"],
            header=header,
            source=_SRC,
            ensure_row_contiguous=True,
        )

    return _cache.get_or_create(key, _build)


def kivi_packed_decode(
    words: mx.array,
    lo: mx.array,
    hi: mx.array,
    tail: mx.array,
    per_channel: bool,
    group_size: int,
    bits: int,
    eps: float = 1e-8,
) -> mx.array:
    """Rebuild the full ``[B, H, n_quantized + S, D]`` K or V tensor.

    Args:
        words: Packed codes, ``[B, H, G, D, w]`` for keys (``per_channel``) or
            ``[B, H, n_quantized, ceil(D/group_size), w]`` for values.
        lo, hi: Group min / max, shaped like ``words`` without its last axis.
        tail: The unquantized rows ``[B, H, S, D]``, ``S >= 1``.
        per_channel: ``True`` for keys (groups along tokens).
        group_size: Elements per group.
        bits: Bits per code, 1 to 8.
        eps: Floor on the group scale.

    Returns:
        Array in ``tail``'s dtype.
    """
    if tail.ndim != 4 or tail.shape[2] < 1:
        raise ValueError(f"kivi_packed_decode: tail must be [B, H, S>=1, D], got {tail.shape}")
    if tail.dtype not in _MLX_TO_METAL_DTYPE or lo.dtype != tail.dtype:
        raise ValueError(f"kivi_packed_decode: unsupported dtypes {tail.dtype} / {lo.dtype}")
    B, H, S, D = tail.shape
    BH = B * H
    n_quantized = words.shape[2] * group_size if per_channel else words.shape[2]
    n = n_quantized + S

    kernel = _kernel(per_channel, group_size, bits, eps, D, _MLX_TO_METAL_DTYPE[tail.dtype])
    (out,) = kernel(
        inputs=[
            words.reshape(BH, *words.shape[2:]),
            lo.reshape(BH, *lo.shape[2:]),
            hi.reshape(BH, *hi.shape[2:]),
            tail.reshape(BH, S, D),
        ],
        grid=(D, n, BH),
        threadgroup=(min(_THREADGROUP, D), 1, 1),
        output_shapes=[(BH, n, D)],
        output_dtypes=[tail.dtype],
    )
    return out.reshape(B, H, n, D)


__all__ = ["kivi_packed_decode"]
