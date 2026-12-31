"""Unit tests for mlx_lm 0.31 / 0.32+ cache compatibility helpers (no MLX required).

Lives in veloxquant_mlx/tests/non_metal/ (deliberately WITHOUT an
__init__.py) — see docs/CI_AND_TESTING.md#the-non_metal-subdirectory.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# Load by file path (parents[2] is veloxquant_mlx/) so this never imports
# veloxquant_mlx/__init__.py, which requires mlx.
_MOD_PATH = Path(__file__).resolve().parents[2] / "cache" / "_mlx_lm_compat.py"
_SPEC = importlib.util.spec_from_file_location("_mlx_lm_compat", _MOD_PATH)
assert _SPEC and _SPEC.loader
_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["_mlx_lm_compat"] = _mod
_SPEC.loader.exec_module(_mod)

reconstruct_mlx_lm_cache = _mod.reconstruct_mlx_lm_cache
get_mlx_kvcache_state = _mod.get_mlx_kvcache_state
set_mlx_kvcache_state = _mod.set_mlx_kvcache_state


# ---------------------------------------------------------------------------
# Stand-ins modelling mlx_lm 0.31.3 vs 0.32+ cache contracts
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Minimal tensor stand-in supporting ``.shape`` and ``[..., :n, :]`` slicing."""

    def __init__(self, length: int, tag: str) -> None:
        self.shape = (1, 2, length, 16)
        self.tag = tag

    def __getitem__(self, item):
        seq_slice = item[1]
        assert isinstance(seq_slice, slice)
        stop = self.shape[2] if seq_slice.stop is None else seq_slice.stop
        return _FakeTensor(stop, f"{self.tag}[:{stop}]")

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _FakeTensor) and self.shape == other.shape and self.tag == other.tag
        )


class _BaseCache031:
    """Models ``mlx_lm==0.31.3`` ``_BaseCache`` (2-arg ``from_state`` + ``meta_state``)."""

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, v):
        if v is not None and v:
            raise ValueError("This cache has no meta_state but a meta_state was set.")

    @classmethod
    def from_state(cls, state, meta_state):
        obj = cls.__new__(cls)
        obj.state = state
        obj.meta_state = meta_state
        return obj


class _KVCache031(_BaseCache031):
    """Models ``mlx_lm==0.31.3`` ``KVCache`` (2-tuple state; fails on ``keys is None``)."""

    def __init__(self) -> None:
        self.keys = None
        self.values = None
        self.offset = 0

    @property
    def state(self):
        if self.offset == self.keys.shape[2]:
            return self.keys, self.values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    @state.setter
    def state(self, v):
        self.keys, self.values = v
        self.offset = self.keys.shape[2]


class _RotatingKVCache031(_BaseCache031):
    """Models ``mlx_lm==0.31.3`` ``RotatingKVCache`` (uses ``meta_state``)."""

    def __init__(self, max_size: int = 32, keep: int = 0) -> None:
        self.keys = None
        self.values = None
        self.keep = keep
        self.max_size = max_size
        self.offset = 0
        self._idx = 0

    @property
    def state(self):
        return self.keys, self.values

    @state.setter
    def state(self, v):
        self.keys, self.values = v

    @property
    def meta_state(self):
        return tuple(map(str, (self.keep, self.max_size, self.offset, self._idx)))

    @meta_state.setter
    def meta_state(self, v):
        self.keep, self.max_size, self.offset, self._idx = map(int, v)


class _KVCache032:
    """Models ``mlx_lm>=0.32`` ``KVCache`` (1-arg ``from_state``, 3-tuple None-safe state)."""

    def __init__(self) -> None:
        self.keys = None
        self.values = None
        self.offset = 0

    @property
    def state(self):
        return self.keys, self.values, self.offset

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset = v

    @classmethod
    def from_state(cls, state):
        obj = cls.__new__(cls)
        obj.state = state
        return obj


class _OptionalMetaCache:
    """Cache with an optional 2nd ``meta_state`` parameter whose default is meaningful."""

    def __init__(self) -> None:
        self.state_val = None
        self.meta_val = "unset"

    @classmethod
    def from_state(cls, state, meta_state="default_sentinel"):
        obj = cls.__new__(cls)
        obj.state_val = state
        obj.meta_val = meta_state
        return obj


# ---------------------------------------------------------------------------
# reconstruct_mlx_lm_cache tests (persistence.py)
# ---------------------------------------------------------------------------


def test_reconstruct_031_kvcache_with_and_without_meta_state() -> None:
    k, v = _FakeTensor(8, "k"), _FakeTensor(8, "v")

    restored = reconstruct_mlx_lm_cache(_KVCache031, (k, v), "", has_meta_state=True)
    assert isinstance(restored, _KVCache031)
    assert restored.keys == k and restored.values == v and restored.offset == 8

    # A file saved on 0.32+ has no meta_state key; 0.31 still requires the 2nd arg.
    restored_no_meta = reconstruct_mlx_lm_cache(_KVCache031, (k, v), has_meta_state=False)
    assert restored_no_meta.keys == k and restored_no_meta.offset == 8


def test_reconstruct_031_rotating_kvcache_preserves_meta_state() -> None:
    k, v = _FakeTensor(32, "k"), _FakeTensor(32, "v")
    meta = ("4", "32", "96", "12")
    restored = reconstruct_mlx_lm_cache(_RotatingKVCache031, (k, v), meta, has_meta_state=True)
    assert restored.keys == k and restored.values == v
    assert (restored.keep, restored.max_size, restored.offset, restored._idx) == (4, 32, 96, 12)


def test_reconstruct_032_kvcache_one_arg_from_state() -> None:
    k, v = _FakeTensor(8, "k"), _FakeTensor(8, "v")
    restored = reconstruct_mlx_lm_cache(_KVCache032, (k, v, 8), has_meta_state=False)
    assert isinstance(restored, _KVCache032)
    assert (restored.keys, restored.values, restored.offset) == (k, v, 8)

    # If a 1-arg class still accepts a meta_state attribute from an older file, set it.
    restored_with_meta = reconstruct_mlx_lm_cache(
        _KVCache032, (k, v, 8), "extra", has_meta_state=True
    )
    assert restored_with_meta.meta_state == "extra"


def test_reconstruct_optional_meta_state_preserves_default_when_absent() -> None:
    with_meta = reconstruct_mlx_lm_cache(_OptionalMetaCache, ("s",), "custom", has_meta_state=True)
    assert with_meta.state_val == ("s",) and with_meta.meta_val == "custom"

    without_meta = reconstruct_mlx_lm_cache(_OptionalMetaCache, ("s",), has_meta_state=False)
    assert without_meta.state_val == ("s",) and without_meta.meta_val == "default_sentinel"


# ---------------------------------------------------------------------------
# get_mlx_kvcache_state / set_mlx_kvcache_state tests (vecinfer_cache.py)
# ---------------------------------------------------------------------------


def test_031_kvcache_state_empty_and_nonempty_round_trip() -> None:
    empty = _KVCache031()
    assert get_mlx_kvcache_state(_KVCache031, empty) == (None, None)

    # Restoring an empty state onto a previously populated cache resets it cleanly.
    populated = _KVCache031()
    populated.keys = _FakeTensor(16, "k")
    populated.values = _FakeTensor(16, "v")
    populated.offset = 8
    assert get_mlx_kvcache_state(_KVCache031, populated) == (
        _FakeTensor(8, "k[:8]"),
        _FakeTensor(8, "v[:8]"),
    )

    dst = _KVCache031()
    saved = get_mlx_kvcache_state(_KVCache031, populated)
    assert len(get_mlx_kvcache_state(_KVCache031, dst)) == 2
    set_mlx_kvcache_state(_KVCache031, dst, saved)
    assert dst.keys == _FakeTensor(8, "k[:8]")
    assert dst.values == _FakeTensor(8, "v[:8]")
    assert dst.offset == 8

    # Overwriting populated cache with empty 0.31 state clears keys/values/offset.
    set_mlx_kvcache_state(_KVCache031, dst, (None, None))
    assert dst.keys is None and dst.values is None and dst.offset == 0


def test_032_kvcache_state_empty_and_nonempty_round_trip() -> None:
    empty = _KVCache032()
    assert get_mlx_kvcache_state(_KVCache032, empty) == (None, None, 0)

    populated = _KVCache032()
    populated.keys = _FakeTensor(16, "k")
    populated.values = _FakeTensor(16, "v")
    populated.offset = 8

    dst = _KVCache032()
    assert len(get_mlx_kvcache_state(_KVCache032, dst)) == 3
    set_mlx_kvcache_state(_KVCache032, dst, get_mlx_kvcache_state(_KVCache032, populated))
    assert (dst.keys, dst.values, dst.offset) == (populated.keys, populated.values, 8)

    set_mlx_kvcache_state(_KVCache032, dst, (None, None, 0))
    assert dst.keys is None and dst.values is None and dst.offset == 0


def test_kvcache_state_helpers_do_not_swallow_real_errors() -> None:
    # Wrong arity for 0.32+ must raise ValueError, not silently clear the cache.
    c32 = _KVCache032()
    with pytest.raises(ValueError):
        set_mlx_kvcache_state(_KVCache032, c32, (None, None))

    # Half-None state on 0.31 must still fail rather than silently dropping values.
    c31 = _KVCache031()
    with pytest.raises(AttributeError):
        set_mlx_kvcache_state(_KVCache031, c31, (None, _FakeTensor(4, "v")))

    # Non-empty cache with a broken keys object still surfaces AttributeError on get.
    broken = _KVCache031()
    broken.keys = object()
    broken.values = object()
    with pytest.raises(AttributeError):
        get_mlx_kvcache_state(_KVCache031, broken)


@pytest.mark.parametrize("base_cls", [_KVCache031, _KVCache032])
def test_stash_mode_round_trip_simulation_for_031_and_032(base_cls: type) -> None:
    """Exercise VecInferKVCache's exact stash-mode getter/setter pattern on both parent APIs."""

    class _StashCache(base_cls):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            super().__init__()
            self._stored_k_indices = None
            self._stored_v_indices = None
            self._stored_S_kv = 0

        @property
        def state(self):
            parent = get_mlx_kvcache_state(base_cls, self)
            if self._stored_k_indices is None:
                return parent
            return (*parent, self._stored_k_indices, self._stored_v_indices)

        @state.setter
        def state(self, v) -> None:
            v = tuple(v)
            n_parent = len(get_mlx_kvcache_state(base_cls, self))
            set_mlx_kvcache_state(base_cls, self, v[:n_parent])
            if len(v) == n_parent + 2:
                self._stored_k_indices, self._stored_v_indices = v[n_parent:]
                self._stored_S_kv = int(self.offset)
            else:
                self._stored_k_indices = None
                self._stored_v_indices = None
                self._stored_S_kv = 0

    # Empty -> empty round trip (failed on 0.31.3 before fix).
    empty_src, empty_dst = _StashCache(), _StashCache()
    empty_dst.state = empty_src.state
    assert empty_dst.keys is None and empty_dst.offset == 0 and empty_dst._stored_S_kv == 0

    # Populated -> fresh empty destination (failed on 0.31.3 before fix).
    src = _StashCache()
    src.keys = _FakeTensor(16, "k")
    src.values = _FakeTensor(16, "v")
    src.offset = 8
    src._stored_k_indices = _FakeTensor(256, "ki")
    src._stored_v_indices = _FakeTensor(256, "vi")
    src._stored_S_kv = 8

    dst = _StashCache()
    dst.state = src.state
    assert dst.offset == 8
    assert dst._stored_S_kv == 8
    assert dst._stored_k_indices == src._stored_k_indices
    assert dst._stored_v_indices == src._stored_v_indices

    # fp16-only state drops stale indices without failing.
    fp16_only = src.state[:-2]
    dst.state = fp16_only
    assert dst.offset == 8
    assert dst._stored_k_indices is None and dst._stored_v_indices is None
    assert dst._stored_S_kv == 0
