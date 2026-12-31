"""Save / load a VeloxQuant prompt cache to a single ``.safetensors`` file (#1033).

``mlx_lm.models.cache.save_prompt_cache`` / ``load_prompt_cache`` cannot
round-trip a VeloxQuant cache:

* the file stores only ``cache.state`` plus the class *name*, and
  ``load_prompt_cache`` looks that name up in mlx_lm's own namespace, so any
  VeloxQuant class raises ``KeyError``;
* ``from_state`` builds the object without ``__init__``, and ``state`` omits
  everything a quantized cache needs to keep decoding identically (config,
  running statistics, quantization frontier, byte counters, eviction scores).

This module stores each cache's full instance state instead, in a tagged,
pickle-free encoding, and rebuilds it by class name from an allowlist. Loading
cannot execute code from the file: only the node types below are decoded and
only known VeloxQuant / mlx_lm cache classes are instantiated.

Caches whose state includes something this encoding cannot represent (a live
quantizer object, a shared cross-layer coordinator, ...) are refused at *save*
time with :class:`PromptCacheNotSupportedError`, so a file that cannot be
loaded is never written.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from veloxquant_mlx.cache._mlx_lm_compat import reconstruct_mlx_lm_cache

__all__ = [
    "PromptCacheNotSupportedError",
    "PromptCacheFormatError",
    "save_prompt_cache",
    "load_prompt_cache",
    "FORMAT_VERSION",
]

FORMAT_VERSION = 1
_MAGIC = "veloxquant_prompt_cache"


class PromptCacheNotSupportedError(ValueError):
    """The cache holds state that cannot be saved faithfully."""


class PromptCacheFormatError(ValueError):
    """The file is not a VeloxQuant prompt cache, or is from an unsupported version."""


# ---------------------------------------------------------------------------
# Class allowlist
# ---------------------------------------------------------------------------
def _velox_cache_classes() -> dict[str, type]:
    """``class name -> class`` for every cache class the factory can build."""
    from veloxquant_mlx.cache.base import _CACHE_CLASS_BY_METHOD, _CACHE_CLASS_VARIANTS

    out: dict[str, type] = {}
    for module_name, class_name in (*_CACHE_CLASS_BY_METHOD.values(), *_CACHE_CLASS_VARIANTS):
        out[class_name] = getattr(importlib.import_module(module_name), class_name)
    return out


def _is_velox_cache(obj: Any) -> bool:
    return type(obj).__module__.startswith("veloxquant_mlx.")


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
_PKG = "veloxquant_mlx."


def _slots_and_dict(obj: Any) -> dict[str, Any]:
    """Every instance attribute of ``obj`` (``__dict__`` plus ``__slots__``)."""
    out: dict[str, Any] = dict(getattr(obj, "__dict__", {}))
    for klass in type(obj).__mro__:
        slots = klass.__dict__.get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name not in ("__dict__", "__weakref__") and hasattr(obj, name):
                out[name] = getattr(obj, name)
    return out


class _Encoder:
    """Turns instance state into a JSON-able schema, moving arrays into ``arrays``.

    Containers and objects are numbered so shared references stay shared after a
    round trip; a reference cycle is refused rather than recursed into.
    """

    def __init__(self, prefix: str, arrays: dict[str, mx.array]) -> None:
        self._prefix = prefix
        self._arrays = arrays
        self._array_keys: dict[int, str] = {}
        self._seen: dict[int, int] = {}
        self._open: set[int] = set()
        self._keepalive: list[Any] = []  # ids are only unique while objects live

    def _put(self, a: mx.array) -> str:
        key = self._array_keys.get(id(a))
        if key is None:
            key = f"{self._prefix}/{len(self._array_keys)}"
            self._array_keys[id(a)] = key
            self._arrays[key] = a
            self._keepalive.append(a)
        return key

    def _node(self, v: Any, path: str, build: Any) -> Any:
        """Encode a shared/mutable node once; later sightings become ``__ref``."""
        if id(v) in self._open:
            raise PromptCacheNotSupportedError(f"attribute {path!r} is part of a reference cycle")
        if id(v) in self._seen:
            return {"__ref": self._seen[id(v)]}
        n = self._seen[id(v)] = len(self._seen)
        self._keepalive.append(v)
        self._open.add(id(v))
        try:
            return build(n)
        finally:
            self._open.discard(id(v))

    def encode(self, v: Any, path: str) -> Any:
        t = type(v)
        if v is None or t in (bool, int, str):
            return v
        if t is float:
            return {"__f": repr(v)} if (v != v or v in (float("inf"), float("-inf"))) else v
        if t is mx.array:
            return {"__a": self._put(v)}
        if isinstance(v, np.ndarray) and t is np.ndarray:
            # Keep the memory order: a Fortran-ordered factor (e.g. a transposed
            # SVD basis) feeds a different matmul layout downstream than a
            # C-ordered copy, which shifts results by an ulp.
            fortran = bool(v.flags.f_contiguous and not v.flags.c_contiguous)
            raw = np.asfortranarray(v) if fortran else np.ascontiguousarray(v)
            blob = mx.array(np.frombuffer(raw.tobytes(order="A"), dtype=np.uint8))
            return {
                "__np": self._put(blob),
                "dtype": raw.dtype.str,
                "shape": list(raw.shape),
                "order": "F" if fortran else "C",
            }
        if isinstance(v, np.generic):
            return self.encode(v.item(), path)
        if t is bytes:
            return {"__b": self._put(mx.array(np.frombuffer(v, dtype=np.uint8)))}
        if t is mx.Dtype:
            return {"__dt": str(v).split(".")[-1]}
        if t is tuple:
            return {"__t": [self.encode(i, f"{path}[{n}]") for n, i in enumerate(v)]}
        if t is list:
            return self._node(
                v,
                path,
                lambda n: {
                    "__l": n,
                    "v": [self.encode(i, f"{path}[{k}]") for k, i in enumerate(v)],
                },
            )
        if t is dict:
            return self._node(
                v,
                path,
                lambda n: {
                    "__d": n,
                    "v": [
                        [self.encode(k, f"{path}.<key>"), self.encode(i, f"{path}[{k!r}]")]
                        for k, i in v.items()
                    ],
                },
            )
        if t in (set, frozenset):
            items = sorted(v, key=repr)
            return {"__s": [self.encode(i, path) for i in items], "frozen": t is frozenset}
        if t.__module__.startswith(_PKG) and "<locals>" not in t.__qualname__:
            ref = f"{t.__module__}:{t.__qualname__}"
            if isinstance(v, tuple) and hasattr(v, "_fields"):  # NamedTuple
                return {"__nt": ref, "v": [self.encode(i, f"{path}[{n}]") for n, i in enumerate(v)]}
            return self._node(
                v,
                path,
                lambda n: {
                    "__o": n,
                    "cls": ref,
                    "attrs": {
                        k: self.encode(i, f"{path}.{k}") for k, i in _slots_and_dict(v).items()
                    },
                },
            )
        raise PromptCacheNotSupportedError(
            f"attribute {path!r} holds a {t.__module__}.{t.__qualname__}, which cannot be saved"
        )


def _resolve_class(ref: str) -> Any:
    """Import ``module:Qualname``, only ever from inside this package."""
    module, _, qual = ref.partition(":")
    if not module.startswith(_PKG):
        raise PromptCacheFormatError(f"refusing to load a class from outside the package: {ref!r}")
    obj: Any = importlib.import_module(module)
    for part in qual.split("."):
        obj = getattr(obj, part, None)
    if not isinstance(obj, type):
        raise PromptCacheFormatError(f"{ref!r} is not a class")
    return obj


class _Decoder:
    def __init__(self, arrays: dict[str, mx.array]) -> None:
        self._arrays = arrays
        self._memo: dict[int, Any] = {}

    def decode(self, n: Any) -> Any:
        if not isinstance(n, dict):
            return n
        if "__ref" in n:
            return self._memo[n["__ref"]]
        if "__f" in n:
            return float(n["__f"])
        if "__a" in n:
            return self._arrays[n["__a"]]
        if "__np" in n:
            raw = np.array(self._arrays[n["__np"]], dtype=np.uint8).tobytes()
            order = n.get("order", "C")
            return (
                np.frombuffer(raw, dtype=np.dtype(n["dtype"]))
                .reshape(n["shape"], order=order)
                .copy(order=order)
            )
        if "__b" in n:
            return np.array(self._arrays[n["__b"]], dtype=np.uint8).tobytes()
        if "__dt" in n:
            dt = getattr(mx, n["__dt"], None)
            if not isinstance(dt, mx.Dtype):
                raise PromptCacheFormatError(f"unknown dtype {n['__dt']!r}")
            return dt
        if "__t" in n:
            return tuple(self.decode(i) for i in n["__t"])
        if "__l" in n:
            out: list[Any] = []
            self._memo[n["__l"]] = out
            out.extend(self.decode(i) for i in n["v"])
            return out
        if "__d" in n:
            d: dict[Any, Any] = {}
            self._memo[n["__d"]] = d
            for k, i in n["v"]:
                d[self.decode(k)] = self.decode(i)
            return d
        if "__s" in n:
            items = [self.decode(i) for i in n["__s"]]
            return frozenset(items) if n.get("frozen") else set(items)
        if "__nt" in n:
            return _resolve_class(n["__nt"])(*[self.decode(i) for i in n["v"]])
        if "__o" in n:
            cls = _resolve_class(n["cls"])
            obj = cls.__new__(cls)
            self._memo[n["__o"]] = obj
            for k, i in n["attrs"].items():
                object.__setattr__(obj, k, self.decode(i))
            return obj
        raise PromptCacheFormatError(f"unrecognised node {sorted(n)!r}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def save_prompt_cache(
    file_name: str | Path,
    cache: list[Any],
    metadata: dict[str, str] | None = None,
) -> None:
    """Save a per-layer cache list (e.g. from ``KVCacheBuilder.for_model``) to one file.

    Args:
        file_name: Destination ``.safetensors`` path.
        cache: The per-layer cache list passed to ``mlx_lm.generate``.
        metadata: Optional string-to-string user metadata, returned by
            ``load_prompt_cache(..., return_metadata=True)``.

    Raises:
        PromptCacheNotSupportedError: a layer's cache cannot be saved
            faithfully. Nothing is written in that case.
    """
    arrays: dict[str, mx.array] = {}
    layers: list[dict[str, Any]] = []
    # One encoder for the whole list: layers that share a coordinator object
    # (xquant, minicache, xkv, ...) must still share it after loading.
    enc = _Encoder("a", arrays)
    for i, c in enumerate(cache):
        if _is_velox_cache(c):
            try:
                attrs = {k: enc.encode(v, k) for k, v in _slots_and_dict(c).items()}
            except PromptCacheNotSupportedError as e:
                raise PromptCacheNotSupportedError(
                    f"layer {i} ({type(c).__name__}): {e}. Saving prompt caches is not "
                    "supported for this method."
                ) from None
            layers.append({"kind": "velox", "class": type(c).__name__, "attrs": attrs})
        else:
            # Non-VeloxQuant layers (e.g. a hybrid model's plain mlx_lm caches):
            # mlx_lm's own contract, ``from_state(state)`` (+ ``meta_state``).
            try:
                entry: dict[str, Any] = {
                    "kind": "mlx_lm",
                    "class": type(c).__name__,
                    "state": enc.encode(c.state, "state"),
                }
                if hasattr(c, "meta_state"):
                    entry["meta_state"] = enc.encode(c.meta_state, "meta_state")
            except PromptCacheNotSupportedError as e:
                raise PromptCacheNotSupportedError(f"layer {i} ({type(c).__name__}): {e}") from None
            layers.append(entry)
    schema = {"version": FORMAT_VERSION, "layers": layers, "user": dict(metadata or {})}
    # safetensors cannot hold zero arrays; keep a sentinel so an empty list still saves.
    arrays.setdefault("__empty__", mx.zeros((1,)))
    mx.save_safetensors(
        str(file_name), arrays, {"format": _MAGIC, "schema": json.dumps(schema, allow_nan=False)}
    )


def load_prompt_cache(file_name: str | Path, return_metadata: bool = False) -> Any:
    """Load a cache list written by :func:`save_prompt_cache`.

    The returned caches continue decoding exactly where the saved ones stopped:
    the next ``update_and_fetch`` returns the same K/V and the byte counters
    carry on from the saved values.

    Args:
        file_name: A file written by :func:`save_prompt_cache`.
        return_metadata: Also return the user metadata given at save time.

    Raises:
        PromptCacheFormatError: not a VeloxQuant prompt-cache file, an
            unsupported version, or it names a class that is not a known cache.
    """
    loaded: Any = mx.load(str(file_name), return_metadata=True)
    arrays: dict[str, mx.array] = loaded[0]
    meta: dict[str, str] = loaded[1]
    if meta.get("format") != _MAGIC:
        raise PromptCacheFormatError(
            f"{file_name} is not a VeloxQuant prompt-cache file (written by "
            "veloxquant_mlx.save_prompt_cache)"
        )
    schema = json.loads(meta["schema"])
    if schema.get("version") != FORMAT_VERSION:
        raise PromptCacheFormatError(
            f"unsupported prompt-cache format version {schema.get('version')!r}; "
            f"this build reads version {FORMAT_VERSION}"
        )
    dec = _Decoder(arrays)
    velox = _velox_cache_classes()
    out: list[Any] = []
    for i, layer in enumerate(schema["layers"]):
        name = layer["class"]
        if layer["kind"] == "velox":
            cls: Any = velox.get(name)
            if cls is None:
                raise PromptCacheFormatError(f"layer {i}: {name!r} is not a known cache class")
            obj = cls.__new__(cls)
            for k, v in layer["attrs"].items():
                object.__setattr__(obj, k, dec.decode(v))
            out.append(obj)
        elif layer["kind"] == "mlx_lm":
            import mlx_lm.models.cache as mlx_cache

            cls = getattr(mlx_cache, name, None)
            if not (isinstance(cls, type) and hasattr(cls, "from_state")):
                raise PromptCacheFormatError(f"layer {i}: {name!r} is not a known mlx_lm cache")
            has_meta_state = "meta_state" in layer
            obj = reconstruct_mlx_lm_cache(
                cls,
                dec.decode(layer["state"]),
                dec.decode(layer["meta_state"]) if has_meta_state else None,
                has_meta_state=has_meta_state,
            )
            out.append(obj)
        else:
            raise PromptCacheFormatError(f"layer {i}: unknown layer kind {layer['kind']!r}")
    return (out, schema["user"]) if return_metadata else out
