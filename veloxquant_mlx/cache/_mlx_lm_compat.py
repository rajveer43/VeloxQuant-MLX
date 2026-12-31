"""Compatibility helpers for ``mlx_lm`` cache state APIs across 0.31 and 0.32+.

``mlx-lm>=0.32.0`` requires Python 3.11+, so Python 3.10 environments install
``mlx-lm==0.31.3``. Two cache-serialization contracts changed between 0.31 and
0.32:

* ``_BaseCache.from_state`` took ``(cls, state, meta_state)`` in 0.31 and
  dropped ``meta_state`` to ``(cls, state)`` in 0.32+.
* ``KVCache.state`` returned a 2-tuple ``(keys, values)`` and indexed
  ``self.keys.shape[2]`` unconditionally (raising ``AttributeError`` on an
  empty cache) in 0.31, whereas 0.32+ returns/accepts a 3-tuple
  ``(keys, values, offset)`` safely even when ``self.keys is None``.

This module has no MLX dependency so it can be unit-tested on Linux as well as
macOS.
"""

from __future__ import annotations

import inspect
from typing import Any


def reconstruct_mlx_lm_cache(
    cls: Any,
    state: Any,
    meta_state: Any = None,
    *,
    has_meta_state: bool = False,
) -> Any:
    """Reconstruct a plain ``mlx_lm`` cache across 0.31 (2-arg) and 0.32+ (1-arg) APIs."""
    sig = inspect.signature(cls.from_state)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        if has_meta_state:
            return cls.from_state(state, meta_state)
        if positional[1].default is inspect.Parameter.empty:
            return cls.from_state(state, "")
    obj = cls.from_state(state)
    if has_meta_state:
        obj.meta_state = meta_state
    return obj


def get_mlx_kvcache_state(cache_cls: Any, instance: Any) -> tuple[Any, ...]:
    """Read ``KVCache.state`` safely even when empty on ``mlx_lm<=0.31``.

    ``mlx_lm>=0.32`` returns ``(self.keys, self.values, self.offset)`` even when
    ``self.keys is None``. ``mlx_lm<=0.31`` returns a 2-tuple and reads
    ``self.keys.shape[2]`` unconditionally, raising ``AttributeError`` on an
    empty cache.
    """
    try:
        return tuple(cache_cls.state.fget(instance))
    except AttributeError:
        if getattr(instance, "keys", None) is None:
            return (None, None)
        raise


def set_mlx_kvcache_state(cache_cls: Any, instance: Any, state: tuple[Any, ...]) -> None:
    """Write ``KVCache.state`` safely even when restoring an empty cache on ``mlx_lm<=0.31``.

    ``mlx_lm>=0.32`` unpacks ``(keys, values, offset)`` and accepts
    ``keys is None``. ``mlx_lm<=0.31`` unpacks ``(keys, values)`` and reads
    ``self.keys.shape[2]``, raising ``AttributeError`` for an empty cache.
    """
    try:
        cache_cls.state.fset(instance, state)
    except AttributeError:
        if len(state) == 2 and state[0] is None and state[1] is None:
            instance.keys = None
            instance.values = None
            instance.offset = 0
            return
        raise
