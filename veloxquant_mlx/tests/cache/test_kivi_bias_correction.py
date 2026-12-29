"""Tests for KIVI attention-score bias correction (#1059).

Covers Tuncer et al. (2026) RTN key quantization bias correction in
:class:`KIVIKVCache`, :class:`KIVIPackedKVCache`, and the patched SDPA
dispatcher in :mod:`veloxquant_mlx.metal.fused_sdpa`:

* disabled-by-default bit-identical compatibility
* config validation & KIVIOptions wiring
* analytical + Monte-Carlo verification of Taylor and exact CGF formulas
* extreme-alpha numerical stability (no NaN/Inf)
* residual fp16 tail zero-bias invariant and constant-group zero-bias
* GQA, multi-batch, prefill chunking, and fp16/bf16/fp32 dtypes
* trim(), state restoration, save_prompt_cache/load_prompt_cache, deepcopy
* KIVIPackedKVCache parity with KIVIKVCache
* SDPA mask preservation (None, 'causal', bool, additive float) + real model wiring
"""

from __future__ import annotations

import copy

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import llama

from veloxquant_mlx import (
    KVCacheBuilder,
    KVCacheConfig,
    KVCacheFactory,
    load_prompt_cache,
    save_prompt_cache,
)
from veloxquant_mlx.cache.kivi_cache import KIVIKVCache
from veloxquant_mlx.cache.options import KIVIOptions
from veloxquant_mlx.core.exceptions import QuantizerConfigError
from veloxquant_mlx.metal import fused_sdpa as fs


def _kv(B: int, H: int, S: int, D: int, seed: int = 0, dtype=mx.float16):
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((B, H, S, D)).astype(np.float32)
    v = rng.standard_normal((B, H, S, D)).astype(np.float32)
    k[..., 0] *= 8.0  # outlier channel so per-channel scales vary substantially
    return mx.array(k).astype(dtype), mx.array(v).astype(dtype)


def _q(B: int, H_q: int, S_q: int, D: int, seed: int = 99, dtype=mx.float16):
    rng = np.random.default_rng(seed)
    return mx.array(rng.standard_normal((B, H_q, S_q, D)).astype(np.float32)).astype(dtype)


def _make(**kw):
    base = {
        "method": "kivi",
        "head_dim": 64,
        "bit_width_inlier": 2,
        "residual_length": 16,
        "kivi_group_size": 32,
        "use_metal_kernels": False,
    }
    base.update(kw)
    return KVCacheFactory.create(KVCacheConfig(**base))


@pytest.fixture
def patched_sdpa():
    import mlx_lm.models.base as base

    fs.unpatch_mlx_lm()
    fs.patch_mlx_lm_for_fused_sdpa()
    try:
        yield base.scaled_dot_product_attention
    finally:
        fs.unpatch_mlx_lm()


# ---------------------------------------------------------------------------
# Config & disabled-by-default invariants
# ---------------------------------------------------------------------------


def test_disabled_by_default_is_bit_identical() -> None:
    c_default = _make()
    c_off = _make(kivi_bias_correction=False)
    k, v = _kv(1, 2, 128, 64, seed=1)
    q = _q(1, 4, 1, 64, seed=2)

    ko1, vo1 = c_default.update_and_fetch(k, v)
    ko2, vo2 = c_off.update_and_fetch(k, v)
    mx.eval(ko1, vo1, ko2, vo2)

    assert mx.array_equal(ko1, ko2).item()
    assert mx.array_equal(vo1, vo2).item()
    assert c_default._k_scales is None
    assert c_off._k_scales is None
    assert c_default.attention_bias(q, scale=64**-0.5) is None
    # Delegates directly to parent mlx_lm KVCache.state (2-tuple on older mlx_lm / py3.10, 3-tuple on newer)
    assert len(c_default.state) == len(super(KIVIKVCache, c_default).state)
    assert len(c_default.state) < 4


def test_options_dataclass_wires_bias_correction() -> None:
    cfg = KVCacheConfig(
        method="kivi",
        head_dim=64,
        options=KIVIOptions(kivi_bias_correction=True, kivi_bias_correction_mode="exact"),
    )
    assert cfg.kivi_bias_correction is True
    assert cfg.kivi_bias_correction_mode == "exact"
    cache = KVCacheFactory.create(cfg)
    assert cache._bias_correction is True
    assert cache._bias_correction_mode == "exact"


@pytest.mark.parametrize("method", ["kivi_sink", "turboquant_rvq", "h2o"])
def test_bias_correction_rejected_for_non_kivi_methods(method: str) -> None:
    with pytest.raises(QuantizerConfigError, match="kivi_bias_correction"):
        KVCacheFactory.create(KVCacheConfig(method=method, head_dim=64, kivi_bias_correction=True))


def test_invalid_bias_mode_rejected() -> None:
    with pytest.raises(QuantizerConfigError, match="kivi_bias_correction_mode"):
        _make(kivi_bias_correction=True, kivi_bias_correction_mode="quadratic")


# ---------------------------------------------------------------------------
# Analytical & statistical correctness of Taylor and exact CGF formulas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["taylor", "exact"])
def test_analytical_bias_matches_reference(mode: str) -> None:
    B, H_kv, H_q, S, S_q, D, gs, r, b = 2, 2, 6, 96, 3, 64, 32, 16, 2
    scale = D**-0.5
    cache = _make(
        head_dim=D,
        bit_width_inlier=b,
        kivi_group_size=gs,
        residual_length=r,
        kivi_bias_correction=True,
        kivi_bias_correction_mode=mode,
    )
    k, v = _kv(B, H_kv, S, D, seed=10, dtype=mx.float32)
    q = _q(B, H_q, S_q, D, seed=11, dtype=mx.float32)
    cache.update_and_fetch(k, v)

    bias = cache.attention_bias(q, scale=scale)
    assert bias is not None
    mx.eval(bias)
    assert bias.shape == (B, H_q, S_q, S)
    assert bias.dtype == mx.float32

    # Reference computation in NumPy float64
    k_np = np.array(k, dtype=np.float64)
    q_np = np.array(q, dtype=np.float64)
    n_q = cache._n_quantized  # 64 (2 groups of 32), 32 residual
    assert n_q == 64
    G = n_q // gs
    kg = k_np[:, :, :n_q, :].reshape(B, H_kv, G, gs, D)
    delta = (kg.max(axis=3) - kg.min(axis=3)) / ((1 << b) - 1)  # [B, H_kv, G, D]
    delta_rep = np.repeat(delta, H_q // H_kv, axis=1)  # [B, H_q, G, D]

    expected = np.zeros((B, H_q, S_q, S), dtype=np.float64)
    for g_idx in range(G):
        d_g = delta_rep[:, :, None, g_idx, :]  # [B, H_q, 1, D]
        if mode == "taylor":
            bg = ((scale**2) / 24.0) * np.sum((q_np**2) * (d_g**2), axis=-1)
        else:
            alpha = 0.5 * scale * np.abs(q_np) * d_g
            term = np.where(alpha < 1e-6, (alpha**2) / 6.0, np.log(np.sinh(alpha) / alpha))
            bg = np.sum(term, axis=-1)
        expected[:, :, :, g_idx * gs : (g_idx + 1) * gs] = -bg[..., None]

    np.testing.assert_allclose(np.array(bias), expected, rtol=1e-5, atol=1e-5)
    # Residual tail must be identically 0.0
    assert np.all(np.array(bias)[:, :, :, n_q:] == 0.0)


def test_taylor_strictly_bounds_exact_and_diverges_at_coarse_steps() -> None:
    """log(sinh(a)/a) <= a^2/6 for all a, with strict overcorrection at large a."""
    cache_t = _make(
        head_dim=32,
        bit_width_inlier=2,
        kivi_group_size=16,
        residual_length=0,
        kivi_bias_correction=True,
        kivi_bias_correction_mode="taylor",
    )
    cache_e = _make(
        head_dim=32,
        bit_width_inlier=2,
        kivi_group_size=16,
        residual_length=0,
        kivi_bias_correction=True,
        kivi_bias_correction_mode="exact",
    )
    k, v = _kv(1, 1, 32, 32, seed=21, dtype=mx.float32)
    q = _q(1, 1, 2, 32, seed=22, dtype=mx.float32) * 8.0  # large alpha regime
    cache_t.update_and_fetch(k, v)
    cache_e.update_and_fetch(k, v)

    bt = np.array(cache_t.attention_bias(q, scale=32**-0.5))
    be = np.array(cache_e.attention_bias(q, scale=32**-0.5))
    # Both are negative; Taylor has larger magnitude (more negative) than exact
    assert np.all(be <= 0.0)
    assert np.all(bt <= be + 1e-6)
    assert np.mean(np.abs(bt)) > np.mean(np.abs(be)) * 1.1


def test_exact_mode_numerically_stable_at_extreme_alpha() -> None:
    """Exact mode must never overflow sinh() even for huge query*scale*Delta."""
    cache = _make(
        head_dim=32,
        bit_width_inlier=2,
        kivi_group_size=16,
        residual_length=0,
        kivi_bias_correction=True,
        kivi_bias_correction_mode="exact",
    )
    k, v = _kv(1, 1, 16, 32, seed=31, dtype=mx.float32)
    k = k * 1e3
    q = _q(1, 1, 1, 32, seed=32, dtype=mx.float32) * 1e3
    cache.update_and_fetch(k, v)
    bias = cache.attention_bias(q, scale=1.0)
    assert bias is not None
    arr = np.array(bias)
    assert np.all(np.isfinite(arr))
    assert np.all(arr < 0.0)


def test_monte_carlo_unbiased_exponentiated_logit() -> None:
    """E[exp(s * q^T (k + eps) - B_exact)] == exp(s * q^T k) under U(-Delta/2, Delta/2)."""
    rng = np.random.default_rng(123)
    D = 32
    scale = D**-0.5
    q_np = rng.standard_normal((1, 1, 1, D)).astype(np.float32)
    delta_np = rng.uniform(0.5, 3.0, size=(D,)).astype(np.float32)

    alpha = 0.5 * scale * np.abs(q_np.reshape(-1)) * delta_np
    b_exact = float(np.sum(np.array(KIVIKVCache._exact_log_sinhc(mx.array(alpha)))))

    # Monte Carlo over 200k independent uniform dither draws
    eps = rng.uniform(-0.5, 0.5, size=(200_000, D)) * delta_np[None, :]
    noise_logits = scale * (eps @ q_np.reshape(-1))
    empirical_log_mgf = float(np.log(np.mean(np.exp(noise_logits))))
    assert abs(empirical_log_mgf - b_exact) < 0.02


# ---------------------------------------------------------------------------
# Residual window, constant groups, prefill chunking, and dtypes
# ---------------------------------------------------------------------------


def test_no_quantized_tokens_returns_none() -> None:
    cache = _make(residual_length=64, kivi_bias_correction=True)
    k, v = _kv(1, 2, 48, 64, seed=40)
    cache.update_and_fetch(k, v)
    assert cache._n_quantized == 0
    assert cache.attention_bias(_q(1, 4, 1, 64), scale=64**-0.5) is None


def test_constant_group_has_zero_bias() -> None:
    cache = _make(
        head_dim=32,
        kivi_group_size=16,
        residual_length=0,
        kivi_bias_correction=True,
        kivi_bias_correction_mode="exact",
    )
    k = mx.ones((1, 2, 16, 32), dtype=mx.float16) * 3.5
    v = mx.zeros((1, 2, 16, 32), dtype=mx.float16)
    cache.update_and_fetch(k, v)
    bias = cache.attention_bias(_q(1, 4, 2, 32), scale=32**-0.5)
    assert bias is not None
    assert np.all(np.array(bias) == 0.0)


@pytest.mark.parametrize("mode", ["taylor", "exact"])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_prefill_chunked_queries_and_dtypes(mode: str, dtype) -> None:
    """Exercise S_q > 16 chunking in exact mode and all three floating dtypes."""
    cache = _make(
        head_dim=64,
        kivi_group_size=16,
        residual_length=8,
        kivi_bias_correction=True,
        kivi_bias_correction_mode=mode,
    )
    k, v = _kv(1, 2, 48, 64, seed=50, dtype=dtype)
    q = _q(1, 4, 40, 64, seed=51, dtype=dtype)
    cache.update_and_fetch(k, v)
    bias = cache.attention_bias(q, scale=64**-0.5)
    assert bias is not None
    assert bias.shape == (1, 4, 40, 48)
    assert bias.dtype == dtype
    arr = np.array(bias.astype(mx.float32))
    assert np.all(np.isfinite(arr))
    assert np.all(arr[..., : cache._n_quantized] <= 0.0)
    assert np.all(arr[..., cache._n_quantized :] == 0.0)


# ---------------------------------------------------------------------------
# trim(), state restoration, prompt-cache persistence, and deepcopy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_trim", [1, 17, 64, 120, 200])
def test_trim_keeps_scales_consistent(n_trim: int) -> None:
    cache = _make(
        head_dim=64,
        kivi_group_size=32,
        residual_length=16,
        kivi_bias_correction=True,
    )
    k, v = _kv(1, 2, 200, 64, seed=60)
    cache.update_and_fetch(k, v)
    cache.trim(n_trim)

    if cache._n_quantized == 0:
        assert cache._k_scales is None
        assert cache.attention_bias(_q(1, 4, 1, 64), scale=64**-0.5) is None
    else:
        assert cache._k_scales is not None
        assert cache._k_scales.shape == (1, 2, cache._n_quantized // 32, 64)
        bias = cache.attention_bias(_q(1, 4, 1, 64), scale=64**-0.5)
        assert bias is not None
        assert bias.shape == (1, 4, 1, cache.offset)
        assert np.all(np.array(bias)[..., cache._n_quantized :] == 0.0)

    # Continuing after trim must succeed and maintain alignment
    k2, v2 = _kv(1, 2, 70, 64, seed=61)
    cache.update_and_fetch(k2, v2)
    assert cache._k_scales is not None
    assert cache._k_scales.shape[2] * 32 == cache._n_quantized
    bias2 = cache.attention_bias(_q(1, 4, 1, 64), scale=64**-0.5)
    assert bias2 is not None and bias2.shape == (1, 4, 1, cache.offset)


@pytest.mark.parametrize("packed", [False, True])
def test_state_setter_restores_scales_and_bias(packed: bool) -> None:
    src = _make(
        head_dim=64,
        kivi_group_size=32,
        residual_length=16,
        kivi_bias_correction=True,
        kivi_packed_storage=packed,
    )
    k, v = _kv(1, 2, 160, 64, seed=70)
    src.update_and_fetch(k, v)
    q = _q(1, 4, 1, 64, seed=71)
    bias_before = src.attention_bias(q, scale=64**-0.5)

    dst = _make(
        head_dim=64,
        kivi_group_size=32,
        residual_length=16,
        kivi_bias_correction=True,
        kivi_packed_storage=packed,
    )
    dst.state = src.state
    assert dst.offset == src.offset
    assert dst._n_quantized == src._n_quantized
    bias_after = dst.attention_bias(q, scale=64**-0.5)
    assert mx.array_equal(bias_before, bias_after).item()

    # Continue decoding on both and verify bit-identical bias
    k_next, v_next = _kv(1, 2, 40, 64, seed=72)
    src.update_and_fetch(k_next, v_next)
    dst.update_and_fetch(k_next, v_next)
    assert mx.array_equal(
        src.attention_bias(q, scale=64**-0.5), dst.attention_bias(q, scale=64**-0.5)
    ).item()


@pytest.mark.parametrize("packed", [False, True])
def test_save_and_load_prompt_cache_preserves_bias(tmp_path, packed: bool) -> None:
    cache = _make(
        head_dim=64,
        kivi_group_size=32,
        residual_length=16,
        kivi_bias_correction=True,
        kivi_bias_correction_mode="exact",
        kivi_packed_storage=packed,
    )
    k, v = _kv(1, 2, 160, 64, seed=80)
    cache.update_and_fetch(k, v)
    q = _q(1, 4, 1, 64, seed=81)
    expected = cache.attention_bias(q, scale=64**-0.5)

    path = tmp_path / f"kivi_bias_{packed}.safetensors"
    save_prompt_cache(path, [cache])
    (loaded,) = load_prompt_cache(path)
    actual = loaded.attention_bias(q, scale=64**-0.5)
    assert mx.array_equal(expected, actual).item()


def test_deepcopy_keeps_scales_independent() -> None:
    cache = _make(kivi_bias_correction=True)
    cache.update_and_fetch(*_kv(1, 2, 160, 64, seed=85))
    q = _q(1, 4, 1, 64, seed=86)
    before = cache.attention_bias(q, scale=64**-0.5)

    clone = copy.deepcopy(cache)
    clone.trim(120)
    clone.update_and_fetch(*_kv(1, 2, 40, 64, seed=87))

    after = cache.attention_bias(q, scale=64**-0.5)
    assert mx.array_equal(before, after).item()


@pytest.mark.parametrize("mode", ["taylor", "exact"])
def test_packed_and_unpacked_kivi_produce_identical_bias(mode: str) -> None:
    plain = _make(kivi_bias_correction=True, kivi_bias_correction_mode=mode)
    packed = _make(
        kivi_bias_correction=True,
        kivi_bias_correction_mode=mode,
        kivi_packed_storage=True,
    )
    for idx, n in enumerate((10, 90, 1, 45)):
        k, v = _kv(1, 2, n, 64, seed=90 + idx)
        plain.update_and_fetch(k, v)
        packed.update_and_fetch(k, v)
    q = _q(1, 6, 3, 64, seed=99)
    b_plain = plain.attention_bias(q, scale=64**-0.5)
    b_packed = packed.attention_bias(q, scale=64**-0.5)
    assert mx.array_equal(b_plain, b_packed).item()


# ---------------------------------------------------------------------------
# SDPA integration & mask preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mask_kind", ["none", "causal", "bool", "additive"])
@pytest.mark.parametrize("s_q", [1, 8])
def test_patched_sdpa_matches_reference_attention(patched_sdpa, mask_kind: str, s_q: int) -> None:
    B, H_kv, H_q, S_kv, D = 1, 2, 4, 96, 64
    scale = D**-0.5
    cache = _make(
        head_dim=D,
        kivi_group_size=32,
        residual_length=16,
        kivi_bias_correction=True,
        kivi_bias_correction_mode="taylor",
    )
    k, v = _kv(B, H_kv, S_kv, D, seed=100, dtype=mx.float32)
    ko, vo = cache.update_and_fetch(k, v)
    q = _q(B, H_q, s_q, D, seed=101, dtype=mx.float32)

    q_pos = mx.arange(S_kv - s_q, S_kv)[:, None]
    k_pos = mx.arange(S_kv)[None, :]
    causal_bool = k_pos <= q_pos

    if mask_kind == "none":
        mask = None
        ref_mask = mx.zeros((s_q, S_kv), dtype=mx.float32)
    elif mask_kind == "causal":
        mask = "causal"
        ref_mask = mx.where(causal_bool, 0.0, float("-inf"))
    elif mask_kind == "bool":
        mask = causal_bool & (k_pos >= q_pos - 40)
        ref_mask = mx.where(mask, 0.0, float("-inf"))
    else:
        mask = mx.where(causal_bool, 0.1, float("-inf")).astype(mx.float32)
        ref_mask = mask

    actual = patched_sdpa(q, ko, vo, cache=cache, scale=scale, mask=mask)

    bias = cache.attention_bias(q, scale=scale)
    expected_fast = mx.fast.scaled_dot_product_attention(
        q, ko, vo, scale=scale, mask=ref_mask + bias
    )
    k_rep = mx.repeat(ko, H_q // H_kv, axis=1)
    v_rep = mx.repeat(vo, H_q // H_kv, axis=1)
    logits = (q @ mx.swapaxes(k_rep, -2, -1)) * scale + ref_mask + bias
    expected_manual = mx.softmax(logits, axis=-1) @ v_rep
    mx.eval(actual, expected_fast, expected_manual)
    np.testing.assert_allclose(np.array(actual), np.array(expected_fast), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.array(actual), np.array(expected_manual), atol=2e-3, rtol=2e-3)


def test_patched_llama_model_bit_identical_when_off_and_active_when_on() -> None:
    mx.random.seed(1059)
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=128,
            num_hidden_layers=2,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=64,
            head_dim=32,
        )
    )
    prompt = mx.array([[i % 64 for i in range(80)]])
    step = mx.array([[7]])

    cfg_off = KVCacheConfig(
        method="kivi",
        bit_width_inlier=2,
        kivi_group_size=16,
        residual_length=8,
        kivi_bias_correction=False,
    )
    cfg_on = KVCacheConfig(
        method="kivi",
        bit_width_inlier=2,
        kivi_group_size=16,
        residual_length=8,
        kivi_bias_correction=True,
        kivi_bias_correction_mode="taylor",
    )

    fs.unpatch_mlx_lm()
    c_unpatched = KVCacheBuilder.for_model(model, cfg_off)
    model(prompt, cache=c_unpatched)
    out_unpatched = model(step, cache=c_unpatched)
    mx.eval(out_unpatched)

    fs.patch_mlx_lm_for_fused_sdpa()
    try:
        c_patched_off = KVCacheBuilder.for_model(model, cfg_off)
        model(prompt, cache=c_patched_off)
        out_patched_off = model(step, cache=c_patched_off)

        c_patched_on = KVCacheBuilder.for_model(model, cfg_on)
        model(prompt, cache=c_patched_on)
        out_patched_on = model(step, cache=c_patched_on)
        mx.eval(out_patched_off, out_patched_on)
    finally:
        fs.unpatch_mlx_lm()

    assert mx.array_equal(out_unpatched, out_patched_off).item()
    assert not mx.array_equal(out_unpatched, out_patched_on).item()
    assert bool(mx.all(mx.isfinite(out_patched_on)).item())
