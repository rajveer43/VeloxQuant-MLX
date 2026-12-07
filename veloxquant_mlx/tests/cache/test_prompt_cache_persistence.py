"""save_prompt_cache / load_prompt_cache round-trip (#1033).

mlx_lm's own save/load cannot restore a VeloxQuant cache (the file holds only
``state`` + a class name, and the loader looks the name up in mlx_lm's
namespace). ``veloxquant_mlx.save_prompt_cache`` stores the full instance
state, so a loaded cache must continue exactly where the saved one stopped.
"""

import json
import typing
import warnings

import mlx.core as mx
import numpy as np
import pytest

import veloxquant_mlx as v
from veloxquant_mlx.cache.base import KVCacheConfig, KVCacheFactory, MethodName
from veloxquant_mlx.cache.persistence import (
    PromptCacheFormatError,
    PromptCacheNotSupportedError,
    load_prompt_cache,
    save_prompt_cache,
)

D = 64
CHUNKS = (96, 16, 1, 8)  # prefill, a chunk, a decode step, a small chunk

#: Methods whose own matmul picks a kernel from array strides. MLX does not expose
#: strides, so a restored cache can differ from the original by one fp16 ulp even
#: though every stored value is identical (palu slices ``V[:, :r]``; a contiguous
#: copy flips the result without any file involved).
_STRIDE_SENSITIVE = {"palu"}


def _data(seed=0):
    rng = np.random.default_rng(seed)

    def one(s):
        return mx.array(rng.standard_normal((1, 2, s, D)).astype(np.float32)).astype(mx.float16)

    return [(one(s), one(s)) for s in CHUNKS]


def _make(method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return KVCacheFactory.create(KVCacheConfig(method=method, head_dim=D))


def _scalars(c):
    return {k: x for k, x in vars(c).items() if isinstance(x, (bool, int, float, str, type(None)))}


_METHODS = [m for m in typing.get_args(MethodName) if hasattr(_make(m), "update_and_fetch")]


@pytest.mark.parametrize("method", _METHODS)
def test_loaded_cache_continues_identically(method, tmp_path):
    first, *rest = _data()
    c = _make(method)
    c.update_and_fetch(*first)
    f = tmp_path / "c.safetensors"
    save_prompt_cache(f, [c])
    (c2,) = load_prompt_cache(f)

    assert type(c2) is type(c)
    assert c2.offset == c.offset
    assert _scalars(c2) == _scalars(c)
    for kv in rest:
        a, b = c.update_and_fetch(*kv), c2.update_and_fetch(*kv)
        for x, y in zip(a, b, strict=True):
            if method in _STRIDE_SENSITIVE:
                np.testing.assert_allclose(
                    np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32)), atol=2e-3
                )
            else:
                assert bool(mx.array_equal(x, y))
    assert c2.offset == c.offset
    assert _scalars(c2) == _scalars(c)


def test_trim_after_load_still_rolls_counters_back(tmp_path):
    """The #1032 ledger is part of the saved state."""
    first, second, *_ = _data()
    c = _make("cachegen")
    c.update_and_fetch(*first)
    ref = (c.compressed_key_bytes, c.fp16_key_bytes)
    c.update_and_fetch(*second)
    save_prompt_cache(tmp_path / "c.safetensors", [c])
    (c2,) = load_prompt_cache(tmp_path / "c.safetensors")
    assert c2.trim(second[0].shape[2]) == second[0].shape[2]
    assert (c2.compressed_key_bytes, c2.fp16_key_bytes) == ref


def test_unsupported_state_is_refused_before_anything_is_written(tmp_path):
    c = _make("kivi")
    c.update_and_fetch(*_data()[0])
    c.callback = lambda: None  # not representable
    f = tmp_path / "c.safetensors"
    with pytest.raises(PromptCacheNotSupportedError, match="callback"):
        save_prompt_cache(f, [c])
    assert not f.exists()


def test_reference_cycle_is_refused(tmp_path):
    c = _make("kivi")
    c.update_and_fetch(*_data()[0])
    c.loop = []
    c.loop.append(c.loop)
    with pytest.raises(PromptCacheNotSupportedError, match="cycle"):
        save_prompt_cache(tmp_path / "c.safetensors", [c])


def test_shared_references_and_special_floats_survive(tmp_path):
    c = _make("kivi")
    c.update_and_fetch(*_data()[0])
    shared = [1, 2]
    c.a, c.b = shared, shared
    c.nan, c.inf, c.table = float("nan"), float("-inf"), {1: (2, "x"), "k": None}
    c.dt, c.np = mx.bfloat16, np.arange(6, dtype=np.float64).reshape(2, 3).T
    c.blob, c.frozen = b"\x00\xffabc", frozenset({3, 1})
    save_prompt_cache(tmp_path / "c.safetensors", [c])
    (c2,) = load_prompt_cache(tmp_path / "c.safetensors")
    assert c2.a is c2.b and c2.a == [1, 2]
    assert np.isnan(c2.nan) and c2.inf == float("-inf")
    assert c2.table == {1: (2, "x"), "k": None} and isinstance(c2.table[1], tuple)
    assert c2.dt == mx.bfloat16 and c2.blob == b"\x00\xffabc" and c2.frozen == frozenset({1, 3})
    assert c2.np.dtype == np.float64 and c2.np.flags.f_contiguous
    np.testing.assert_array_equal(c2.np, c.np)


def test_shared_cross_layer_coordinator_stays_shared(tmp_path):
    from veloxquant_mlx.cache.xquant_cache import XQuantKVCache
    from veloxquant_mlx.cache.xquant_coordinator import XQuantCoordinator

    cfg = KVCacheConfig(method="xquant", head_dim=D)
    coord = XQuantCoordinator()
    anchor = XQuantKVCache(cfg, role="anchor", group_id=0, coordinator=coord, n_readers=1)
    reuse = XQuantKVCache(cfg, role="reuse", group_id=0, coordinator=coord, n_readers=1)
    first, second, *_ = _data()
    for kv in (first,):
        anchor.update_and_fetch(*kv)
        reuse.update_and_fetch(*kv)
    save_prompt_cache(tmp_path / "c.safetensors", [anchor, reuse])
    a2, r2 = load_prompt_cache(tmp_path / "c.safetensors")
    assert a2._coord is r2._coord and a2._coord is not coord
    ref = [anchor.update_and_fetch(*second), reuse.update_and_fetch(*second)]
    got = [a2.update_and_fetch(*second), r2.update_and_fetch(*second)]
    for x, y in zip(ref, got, strict=True):
        assert all(bool(mx.array_equal(p, q)) for p, q in zip(x, y, strict=True))


def test_mixed_velox_and_plain_mlx_lm_layers(tmp_path):
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    kv = _data()[0]
    plain, rot, vel = KVCache(), RotatingKVCache(max_size=32), _make("kivi")
    for c in (plain, rot, vel):
        c.update_and_fetch(*kv)
    save_prompt_cache(tmp_path / "c.safetensors", [plain, rot, vel], metadata={"model": "x"})
    layers, meta = load_prompt_cache(tmp_path / "c.safetensors", return_metadata=True)
    assert [type(c).__name__ for c in layers] == ["KVCache", "RotatingKVCache", "KIVIKVCache"]
    assert meta == {"model": "x"}
    assert [c.offset for c in layers] == [plain.offset, rot.offset, vel.offset]
    nxt = _data(1)[1]
    for orig, back in zip((plain, rot, vel), layers, strict=True):
        for x, y in zip(orig.update_and_fetch(*nxt), back.update_and_fetch(*nxt), strict=True):
            assert bool(mx.array_equal(x, y))


def test_empty_list_and_top_level_export(tmp_path):
    save_prompt_cache(tmp_path / "e.safetensors", [])
    assert load_prompt_cache(tmp_path / "e.safetensors") == []
    assert v.save_prompt_cache is save_prompt_cache and v.load_prompt_cache is load_prompt_cache


def test_foreign_file_is_rejected(tmp_path):
    from mlx_lm.models.cache import KVCache
    from mlx_lm.models.cache import save_prompt_cache as mlx_save

    c = KVCache()
    c.update_and_fetch(*_data()[0])
    mlx_save(str(tmp_path / "m.safetensors"), [c])
    with pytest.raises(PromptCacheFormatError, match="not a VeloxQuant"):
        load_prompt_cache(tmp_path / "m.safetensors")


def _rewrite_schema(path, edit):
    arrays, meta = mx.load(str(path), return_metadata=True)
    schema = json.loads(meta["schema"])
    edit(schema)
    mx.save_safetensors(str(path), arrays, {**meta, "schema": json.dumps(schema)})


def test_tampered_files_cannot_load_unknown_or_foreign_classes(tmp_path):
    c = _make("kivi")
    c.update_and_fetch(*_data()[0])
    f = tmp_path / "c.safetensors"

    save_prompt_cache(f, [c])
    _rewrite_schema(f, lambda s: s.update(version=99))
    with pytest.raises(PromptCacheFormatError, match="version"):
        load_prompt_cache(f)

    save_prompt_cache(f, [c])
    _rewrite_schema(f, lambda s: s["layers"][0].update({"class": "NotACache"}))
    with pytest.raises(PromptCacheFormatError, match="not a known cache class"):
        load_prompt_cache(f)

    # An object node pointing outside the package must never be imported.
    save_prompt_cache(f, [c])
    _rewrite_schema(
        f,
        lambda s: s["layers"][0]["attrs"].update(
            evil={"__o": 9999, "cls": "os:system", "attrs": {}}
        ),
    )
    with pytest.raises(PromptCacheFormatError, match="outside the package"):
        load_prompt_cache(f)
