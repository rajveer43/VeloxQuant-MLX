"""Tests for KIVIPackedKVCache — KIVI with the quantized region stored packed.

The contract is: output bit-identical to KIVIKVCache, with less memory
actually resident.
"""

from __future__ import annotations

import copy
import gc

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from veloxquant_mlx import load_prompt_cache, save_prompt_cache
from veloxquant_mlx.cache.base import KVCacheConfig, KVCacheFactory
from veloxquant_mlx.cache.kivi_cache import KIVIKVCache
from veloxquant_mlx.cache.kivi_packed_cache import KIVIPackedKVCache
from veloxquant_mlx.core.exceptions import QuantizerConfigError
from veloxquant_mlx.metal import metal_available


def _config(**kw):
    base = {
        "method": "kivi",
        "head_dim": 64,
        "bit_width_inlier": 2,
        "residual_length": 16,
        "kivi_group_size": 32,
        "use_metal_kernels": False,
    }
    base.update(kw)
    return KVCacheConfig(**base)


def _pair(**kw):
    return (
        KVCacheFactory.create(_config(**kw)),
        KVCacheFactory.create(_config(kivi_packed_storage=True, **kw)),
    )


def _kv(S, B=2, H=3, D=64, seed=0, dtype=mx.float16):
    rng = np.random.default_rng(seed)
    k, v = (rng.standard_normal((B, H, S, D)).astype(np.float32) for _ in range(2))
    k[..., 3] *= 25  # an outlier channel, so group ranges differ widely
    return mx.array(k).astype(dtype), mx.array(v).astype(dtype)


def _assert_same(a, b):
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert mx.array_equal(x, y).item()


def _drive(plain, packed, chunks, **kv_kw):
    for i, n in enumerate(chunks):
        k, v = _kv(n, seed=i, **kv_kw)
        _assert_same(plain.update_and_fetch(k, v), packed.update_and_fetch(k, v))
        assert packed.offset == plain.offset
        assert packed._n_quantized == plain._n_quantized


def test_factory_selects_packed_class_only_when_asked() -> None:
    plain, packed = _pair()
    assert type(plain) is KIVIKVCache
    assert type(packed) is KIVIPackedKVCache


@pytest.mark.parametrize("method", ["kivi_sink", "turboquant_rvq"])
def test_flag_is_rejected_for_other_methods(method) -> None:
    with pytest.raises(QuantizerConfigError, match="kivi_packed_storage"):
        KVCacheFactory.create(_config(method=method, kivi_packed_storage=True))


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("group_size", [8, 32])
def test_output_bit_identical(bits, group_size) -> None:
    plain, packed = _pair(bit_width_inlier=bits, kivi_group_size=group_size)
    _drive(plain, packed, [5, 70, 1, 1, 33, 1, 64])


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_output_bit_identical_across_dtypes(dtype) -> None:
    plain, packed = _pair()
    _drive(plain, packed, [90, 1, 40], dtype=dtype)


@pytest.mark.parametrize("head_dim", [40, 96])
def test_output_bit_identical_with_ragged_value_groups(head_dim) -> None:
    plain, packed = _pair(head_dim=head_dim)
    _drive(plain, packed, [90, 1, 40], D=head_dim)


def test_matches_metal_kernel_path() -> None:
    plain = KVCacheFactory.create(_config(use_metal_kernels=None))
    packed = KVCacheFactory.create(_config(kivi_packed_storage=True))
    _drive(plain, packed, [200, 1, 40])


@pytest.mark.parametrize("n_trim", [1, 17, 60, 120, 199, 500])
def test_trim_then_continue_bit_identical(n_trim) -> None:
    plain, packed = _pair()
    _drive(plain, packed, [200])
    assert packed.trim(n_trim) == plain.trim(n_trim)
    assert packed.offset == plain.offset
    assert packed._n_quantized == plain._n_quantized
    _drive(plain, packed, [1, 1, 80])


@pytest.mark.metal
@pytest.mark.skipif(not metal_available(), reason="needs a Metal device")
@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize(
    "head_dim,group_size,dtype",
    [(64, 32, mx.float16), (96, 32, mx.bfloat16), (40, 8, mx.float32), (128, 64, mx.float16)],
)
def test_decode_kernel_bit_identical_to_mlx_path(bits, head_dim, group_size, dtype) -> None:
    kw = {"bit_width_inlier": bits, "head_dim": head_dim, "kivi_group_size": group_size}
    mlx_path = KVCacheFactory.create(_config(kivi_packed_storage=True, **kw))
    metal = KVCacheFactory.create(
        _config(kivi_packed_storage=True, **{**kw, "use_metal_kernels": True})
    )
    _drive(mlx_path, metal, [150, 1, 70], D=head_dim, dtype=dtype)
    assert metal._use_metal, "the kernel failed and the cache silently fell back"
    assert metal.trim(90) == mlx_path.trim(90)
    _drive(mlx_path, metal, [1, 80], D=head_dim, dtype=dtype)


@pytest.mark.parametrize("use_metal", [False, None])
def test_no_residual_window(use_metal) -> None:
    """residual_length=0 leaves an empty tail after an aligned flush."""
    plain = KVCacheFactory.create(_config(residual_length=0))
    packed = KVCacheFactory.create(
        _config(residual_length=0, kivi_packed_storage=True, use_metal_kernels=use_metal)
    )
    _drive(plain, packed, [64, 1, 31])


def test_stored_bytes_match_the_accounting_estimate() -> None:
    """For b in {1,2,4,8} the real packed size equals what KIVIKVCache claims."""
    plain, packed = _pair(residual_length=128)
    _drive(plain, packed, [1000, 1, 1])
    assert packed.compressed_key_bytes == plain.compressed_key_bytes
    assert packed.compressed_value_bytes == plain.compressed_value_bytes
    assert packed.residual_fp16_bytes == plain.residual_fp16_bytes
    assert packed.effective_compression_ratio == pytest.approx(plain.effective_compression_ratio)
    assert packed.nbytes == (
        packed.compressed_key_bytes + packed.compressed_value_bytes + packed.residual_fp16_bytes
    )


def _held_bytes(make, steps, layers=8) -> int:
    """Active MLX memory held by ``layers`` caches after feeding ``steps``."""

    def active():
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        return mx.get_active_memory()

    base = active()
    caches = [make() for _ in range(layers)]
    for i, n in enumerate(steps):
        for layer, c in enumerate(caches):
            # Distinct data per layer, as in a model: identical inputs would
            # let caches share one buffer and hide what each really holds.
            k, v = _kv(n, B=1, H=8, seed=1000 * i + layer)
            out = c.update_and_fetch(k, v)
            mx.eval(out, c.state)
    del k, v, out, c
    held = active() - base
    del caches
    return held


def _packed():
    return KVCacheFactory.create(_config(kivi_packed_storage=True))


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([512] * 4 + [1] * 40, id="chunked-prefill-then-decode"),
        # Ends on a flush: a stored slice would pin the whole prefill block,
        # which later decode steps would hide by replacing the tail.
        pytest.param([4096], id="prefill-only"),
    ],
)
def test_resident_memory_actually_shrinks(steps) -> None:
    """Measured on the device, over several layers: slices that pin their parent
    buffer would not show up in nbytes."""
    fp16 = _held_bytes(KVCache, steps)
    packed = _held_bytes(_packed, steps)
    nbytes = 8 * 2 * 8 * sum(steps) * 64 * 2  # layers * K+V * H * tokens * D * bytes
    assert fp16 >= nbytes
    assert packed < 0.3 * nbytes, f"packed holds {packed} of {nbytes} fp16 bytes"


def test_hidden_from_batching_and_requantization() -> None:
    _, packed = _pair()
    assert not hasattr(packed, "merge")
    assert not hasattr(packed, "to_quantized")
    assert not hasattr(packed, "bits")
    assert packed.is_trimmable()
    assert packed.empty()


def test_deepcopy_is_independent() -> None:
    """mlx_lm.server reuses a prompt cache via deepcopy + trim."""
    plain, packed = _pair()
    _drive(plain, packed, [200])
    clone = copy.deepcopy(packed)
    clone.trim(150)
    clone.update_and_fetch(*_kv(10, seed=99))
    _drive(plain, packed, [1, 40])


def test_save_and_load_continue_identically(tmp_path) -> None:
    plain, packed = _pair()
    _drive(plain, packed, [200, 1])
    path = tmp_path / "kivi_packed.safetensors"
    save_prompt_cache(path, [packed])
    (loaded,) = load_prompt_cache(path)
    assert type(loaded) is KIVIPackedKVCache
    _drive(plain, loaded, [1, 70])
