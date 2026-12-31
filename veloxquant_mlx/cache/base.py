"""Central KV-cache configuration, factory, and per-model builder.

Defines :class:`KVCacheConfig` (one dataclass holding every method's
hyperparameters — over 40 quantization/eviction methods share this single
config surface, each namespacing its own fields with a method-specific
prefix), :class:`KVCacheFactory` (dispatches ``config.method`` to the
matching concrete cache class), and :class:`KVCacheBuilder` (a fluent
builder plus ``for_model()``, which constructs one cache per language-model
layer — handling per-layer bit-width schedules, hybrid-attention models, and
methods that need a shared cross-layer coordinator such as XQuant, MiniCache,
xKV, PyramidKV, CacheGen, SqueezeAttention, and ChunkKV layer-reuse).
:data:`STANDALONE_METHODS` marks the methods whose cache implements
VeloxQuant's own :class:`~veloxquant_mlx.core.abstractions.KVCache` ABC
instead of ``mlx_lm``'s serving protocol, so ``for_model()`` can reject them
with a clear error rather than failing deep inside generation.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import warnings
from dataclasses import dataclass, field
from dataclasses import fields as dataclasses_fields
from dataclasses import replace as dataclasses_replace
from typing import Any, Literal, cast

from mlx_lm.models.cache import KVCache as _MLXKVCache

from veloxquant_mlx.core.abstractions import ArtifactStore, KVCache, QuantizationObserver
from veloxquant_mlx.core.exceptions import QuantizerConfigError

# Methods whose cache class implements VeloxQuant's own KVCache ABC
# (append_key/append_value/attend/memory_bytes) instead of subclassing
# mlx_lm.models.cache.KVCache (update_and_fetch/nbytes/state/trim/merge/
# meta_state). mlx_lm.generate() drives caches purely through the latter
# interface via model.make_cache() -> cache.update_and_fetch(...), so an
# object built from one of these methods does not satisfy that contract and
# either crashes or silently produces wrong output deep inside generation
# instead of failing at config/patch time. Verified against the codebase in
# https://github.com/rajveer43/VeloxQuant-MLX/issues/27: these are the 5
# "standalone" methods among the 40 in the registry; all others subclass
# mlx_lm's KVCache and are safe to wire into patch_model_kv_cache /
# KVCacheBuilder.for_model for live mlx_lm serving.
STANDALONE_METHODS = frozenset(
    {
        "turboquant_prod",
        "turboquant_mse",
        "polar",
        "qjl",
        "spectral",
    }
)

# Every method name KVCacheConfig.method accepts. Named so call sites that
# build a method string dynamically (registry.py's probes, which read this
# same set back via typing.get_type_hints/get_args on KVCacheConfig) have a
# cast target instead of re-inlining the Literal.
MethodName = Literal[
    "turboquant_prod",
    "turboquant_mse",
    "turboquant_rvq",
    "polar",
    "qjl",
    "vecinfer",
    "spectral",
    "kivi",
    "kivi_sink",
    "svdq",
    "kitty",
    "adakv",
    "xquant",
    "kvquant",
    "palu",
    "cachegen",
    "minicache",
    "gear",
    "zipcache",
    "snapkv",
    "streaming_llm",
    "h2o",
    "tova",
    "pyramidkv",
    "squeeze",
    "chunkkv",
    "cam",
    "xkv",
    "nsnquant",
    "knorm",
    "skvq",
    "qfilters",
    "keyformer",
    "morphkv",
    "kvzip",
    "kvtc",
    "curdkv",
    "nestedkv",
    "amc",
    "a2ats",
    "anchorkv",
    "rocketkv",
    "age_tiered",
]

# Single source of truth mapping each MethodName to the (module, class name)
# that implements it, resolved lazily by KVCacheFactory.create() via
# importlib so that constructing one cache only imports that method's
# module instead of eagerly importing all ~40 on every call. Also the
# source for the factory's "unknown method" error message, so the valid-
# methods list can never drift from what's actually dispatchable.
_CACHE_CLASS_BY_METHOD: dict[str, tuple[str, str]] = {
    "turboquant_prod": ("veloxquant_mlx.cache.turboquant_cache", "TurboQuantKVCache"),
    "turboquant_mse": ("veloxquant_mlx.cache.turboquant_cache", "TurboQuantKVCache"),
    "turboquant_rvq": ("veloxquant_mlx.cache.turboquant_rvq_cache", "TurboQuantRVQKVCache"),
    "polar": ("veloxquant_mlx.cache.polar_cache", "PolarQuantKVCache"),
    "qjl": ("veloxquant_mlx.cache.qjl_cache", "QJLKVCache"),
    "vecinfer": ("veloxquant_mlx.cache.vecinfer_cache", "VecInferKVCache"),
    "spectral": ("veloxquant_mlx.cache.spectral_cache", "SpectralQuantKVCache"),
    "kivi": ("veloxquant_mlx.cache.kivi_cache", "KIVIKVCache"),
    "kivi_sink": ("veloxquant_mlx.cache.sink_cache", "SinkProtectedKVCache"),
    "svdq": ("veloxquant_mlx.cache.svdq_cache", "SVDqKVCache"),
    "kitty": ("veloxquant_mlx.cache.kitty_cache", "KittyKVCache"),
    "adakv": ("veloxquant_mlx.cache.adakv_cache", "AdaKVCache"),
    # Single-cache construction yields a degenerate (coordinator-less)
    # anchor. Cross-layer reuse requires KVCacheBuilder.for_model(), which
    # builds the shared XQuantCoordinator and assigns anchor/reuse roles.
    "xquant": ("veloxquant_mlx.cache.xquant_cache", "XQuantKVCache"),
    "kvquant": ("veloxquant_mlx.cache.kvquant_cache", "KVQuantKVCache"),
    "palu": ("veloxquant_mlx.cache.palu_cache", "PALUKVCache"),
    "cachegen": ("veloxquant_mlx.cache.cachegen_cache", "CacheGenKVCache"),
    # Single-cache construction yields a degenerate (coordinator-less)
    # primary that behaves as lossless fp16 passthrough. Cross-layer
    # merging requires KVCacheBuilder.for_model(), which builds the
    # shared MiniCacheCoordinator and assigns primary/merge roles.
    "minicache": ("veloxquant_mlx.cache.minicache_cache", "MiniCacheKVCache"),
    "gear": ("veloxquant_mlx.cache.gear_cache", "GEARKVCache"),
    "zipcache": ("veloxquant_mlx.cache.zipcache_cache", "ZipCacheKVCache"),
    "snapkv": ("veloxquant_mlx.cache.snapkv_cache", "SnapKVKVCache"),
    "streaming_llm": ("veloxquant_mlx.cache.streaming_llm_cache", "StreamingLLMKVCache"),
    "h2o": ("veloxquant_mlx.cache.h2o_cache", "H2OKVCache"),
    "tova": ("veloxquant_mlx.cache.tova_cache", "TOVAKVCache"),
    "pyramidkv": ("veloxquant_mlx.cache.pyramidkv_cache", "PyramidKVCache"),
    # Single-cache construction yields a coordinator-less layer that falls
    # back to squeeze_budget (uniform H2O). The 2D data-driven reallocation
    # requires KVCacheBuilder.for_model(), which builds the shared
    # SqueezeCoordinator and re-budgets after prefill.
    "squeeze": ("veloxquant_mlx.cache.squeeze_cache", "SqueezeAttentionCache"),
    # No coordinator: each layer resolves its own chunks independently, so
    # the default for_model path (one ChunkKVCache per layer) is all it
    # needs. chunk_size=1 reduces bit-for-bit to H2O-adapted.
    "chunkkv": ("veloxquant_mlx.cache.chunkkv_cache", "ChunkKVCache"),
    # No coordinator: each layer merges independently, so the default
    # for_model path (one CaMKVCache per layer) is all it needs.
    # cam_merge="drop" reduces bit-for-bit to H2O-adapted.
    "cam": ("veloxquant_mlx.cache.cam_cache", "CaMKVCache"),
    # Single-cache construction yields a degenerate (coordinator-less)
    # standalone member — behaves as per-layer SVD compression with no
    # basis sharing. Cross-layer subspace sharing requires
    # KVCacheBuilder.for_model(), which builds the shared
    # XKVCoordinator and assigns member/group roles.
    "xkv": ("veloxquant_mlx.cache.xkv_cache", "XKVCache"),
    # No coordinator: single-layer wrapper with a chunk-flush residual
    # buffer; the universal codebook is model-independent (synthetic
    # Gaussian), so the default for_model path (one NSNQuantKVCache
    # per layer) is all it needs.
    "nsnquant": ("veloxquant_mlx.cache.nsnquant_cache", "NSNQuantKVCache"),
    # No coordinator: intrinsic key-norm scores need no cross-layer or
    # cross-step state; the default for_model path (one L2NormKVCache
    # per layer) is all it needs.
    "knorm": ("veloxquant_mlx.cache.knorm_cache", "L2NormKVCache"),
    # No coordinator: single-layer chunk-flush wrapper; the channel
    # permutations are per-layer state frozen from the first flushed
    # chunk, so the default for_model path (one SKVQKVCache per
    # layer) is all it needs.
    "skvq": ("veloxquant_mlx.cache.skvq_cache", "SKVQKVCache"),
    # No coordinator: the query-agnostic filter is per-layer state
    # frozen from the first observed chunk (projection scorer), so the
    # default for_model path (one QFiltersKVCache per layer) suffices.
    "qfilters": ("veloxquant_mlx.cache.qfilters_cache", "QFiltersKVCache"),
    # No coordinator: the Gumbel-regularized accumulating scorer is
    # per-layer per-head state; the default for_model path (one
    # KeyformerKVCache per layer) is all it needs.
    "keyformer": ("veloxquant_mlx.cache.keyformer_cache", "KeyformerKVCache"),
    # No coordinator: recent-window correlation retention is per-layer
    # per-head state recomputed each step; the default for_model path
    # (one MorphKVKVCache per layer) is all it needs.
    "morphkv": ("veloxquant_mlx.cache.morphkv_cache", "MorphKVKVCache"),
    # No coordinator: context-reconstruction reliance is per-layer
    # per-head state recomputed each step; the default for_model path
    # (one KVzipKVCache per layer) is all it needs.
    "kvzip": ("veloxquant_mlx.cache.kvzip_cache", "KVzipKVCache"),
    # No coordinator: local PCA basis + DP-optimal bit allocation are
    # fit once per (batch, head) at prefill and frozen thereafter; the
    # default for_model path (one KVTCKVCache per layer) is all it
    # needs.
    "kvtc": ("veloxquant_mlx.cache.kvtc_cache", "KVTCKVCache"),
    # No coordinator: value-aware leverage-score eviction is per-layer
    # per-head state recomputed each step; the default for_model path
    # (one CurDKVKVCache per layer) is all it needs.
    "curdkv": ("veloxquant_mlx.cache.curdkv_cache", "CurDKVKVCache"),
    # No coordinator: multi-scale ensembled scoring, head-adaptive
    # blend, and cross-head budget competition all run once per
    # (batch, layer) at prefill end and freeze thereafter; the
    # default for_model path (one NestedKVKVCache per layer) is all
    # it needs.
    "nestedkv": ("veloxquant_mlx.cache.nestedkv_cache", "NestedKVKVCache"),
    # No coordinator: per-token saliency scoring, tier assignment, rank
    # masking, and quantization all run independently every step
    # (prefill and decode alike); the default for_model path (one
    # AMCKVCache per layer) is all it needs.
    "amc": ("veloxquant_mlx.cache.amc_cache", "AMCKVCache"),
    # No coordinator: windowed RoPE regime selection, retrieval-set
    # split, and query-aware codebook assignment all run
    # independently every step (prefill and decode alike, using
    # the incoming key as a proxy query — see a2ats_cache.py's
    # module docstring); the default for_model path (one
    # A2ATSKVCache per layer) is all it needs.
    "a2ats": ("veloxquant_mlx.cache.a2ats_cache", "A2ATSKVCache"),
    # No coordinator: anchor selection, per-token assignment/
    # projection, utility scoring, and cross-head residual-budget
    # allocation all run once per (batch, layer) at prefill end and
    # freeze thereafter; the default for_model path (one
    # AnchorKVKVCache per layer) is all it needs.
    "anchorkv": ("veloxquant_mlx.cache.anchorkv_cache", "AnchorKVKVCache"),
    # No coordinator: stage-1 SnapKV eviction and stage-2 HSA paged
    # summaries are both per-layer per-head state recomputed at
    # prefill/decode; the default for_model path (one RocketKVKVCache
    # per layer) is all it needs.
    "rocketkv": ("veloxquant_mlx.cache.rocketkv_cache", "RocketKVKVCache"),
    # No coordinator: age-tier assignment and re-quantization are
    # per-layer per-head state recomputed independently every step
    # (prefill and decode alike, purely from cumulative position);
    # the default for_model path (one AgeTieredKVCache per layer) is
    # all it needs.
    "age_tiered": ("veloxquant_mlx.cache.age_tiered_cache", "AgeTieredKVCache"),
}


# Config-selected storage variants: classes the factory builds that are not a
# method of their own.  persistence.py allows these to be loaded too.
_KIVI_PACKED_CLASS: tuple[str, str] = (
    "veloxquant_mlx.cache.kivi_packed_cache",
    "KIVIPackedKVCache",
)
_CACHE_CLASS_VARIANTS: tuple[tuple[str, str], ...] = (_KIVI_PACKED_CLASS,)


# Methods whose cache class reads KVCacheConfig.bit_width_inlier; every other
# method ignores it (#901). Pinned by a synthetic test over all methods.
_INLIER_BITS_METHODS: frozenset[str] = frozenset(
    {
        "kivi",
        "kivi_sink",
        "turboquant_rvq",
        "turboquant_mse",
        "turboquant_prod",
        "polar",
        "spectral",
    }
)

# Generated from the flat-field groupings in this file's history; maps each
# deprecated flat field name to the options dataclass (in veloxquant_mlx.cache
# .options) that now owns it, for __post_init__ read-through and the
# __setattr__ DeprecationWarning below. See #420.
_FIELD_TO_OPTIONS_CLASS: dict[str, str] = {
    "key_sub_dim": "VecInferOptions",
    "value_sub_dim": "VecInferOptions",
    "key_codebook_bits": "VecInferOptions",
    "value_codebook_bits": "VecInferOptions",
    "residual_length": "VecInferOptions",
    "kivi_group_size": "KIVIOptions",
    "kivi_packed_storage": "KIVIOptions",
    "kivi_bias_correction": "KIVIOptions",
    "kivi_bias_correction_mode": "KIVIOptions",
    "svdq_rank": "SVDqOptions",
    "svdq_energy_threshold": "SVDqOptions",
    "svdq_bit_schedule": "SVDqOptions",
    "svdq_group_size": "SVDqOptions",
    "kitty_hi_fraction": "KittyOptions",
    "kitty_hi_bit": "KittyOptions",
    "kitty_lo_bit": "KittyOptions",
    "kitty_group_size": "KittyOptions",
    "adakv_target_avg_bits": "AdaKVOptions",
    "adakv_lo_bit": "AdaKVOptions",
    "adakv_mid_bit": "AdaKVOptions",
    "adakv_hi_bit": "AdaKVOptions",
    "adakv_group_size": "AdaKVOptions",
    "adakv_update_interval": "AdaKVOptions",
    "adakv_importance": "AdaKVOptions",
    "adakv_obs_window": "AdaKVOptions",
    "xquant_group_size": "XQuantOptions",
    "xquant_base_bits": "XQuantOptions",
    "xquant_residual_bits": "XQuantOptions",
    "xquant_group_quant_size": "XQuantOptions",
    "xquant_max_ctx": "XQuantOptions",
    "kvquant_bits": "KVQuantOptions",
    "kvquant_outlier_fraction": "KVQuantOptions",
    "kvquant_group_size": "KVQuantOptions",
    "kvquant_lloyd_iters": "KVQuantOptions",
    "kvquant_refit_interval": "KVQuantOptions",
    "kvquant_n_sink": "KVQuantOptions",
    "palu_rank": "PALUOptions",
    "palu_energy_threshold": "PALUOptions",
    "palu_n_head_groups": "PALUOptions",
    "palu_hi_bit": "PALUOptions",
    "palu_lo_bit": "PALUOptions",
    "palu_hi_fraction": "PALUOptions",
    "palu_group_size": "PALUOptions",
    "palu_quantize_values": "PALUOptions",
    "palu_min_fit_rows": "PALUOptions",
    "cachegen_bits": "CacheGenOptions",
    "cachegen_group_size": "CacheGenOptions",
    "cachegen_use_delta": "CacheGenOptions",
    "cachegen_per_channel": "CacheGenOptions",
    "cachegen_layer_groups": "CacheGenOptions",
    "cachegen_resolved_bits": "CacheGenOptions",
    "minicache_start_frac": "MiniCacheOptions",
    "minicache_group_size": "MiniCacheOptions",
    "minicache_retention_threshold": "MiniCacheOptions",
    "minicache_slerp_t": "MiniCacheOptions",
    "minicache_max_ctx": "MiniCacheOptions",
    "gear_bits": "GEAROptions",
    "gear_rank": "GEAROptions",
    "gear_energy_threshold": "GEAROptions",
    "gear_sparse_fraction": "GEAROptions",
    "gear_group_size": "GEAROptions",
    "gear_quantize_values": "GEAROptions",
    "zipcache_hi_bits": "ZipCacheOptions",
    "zipcache_lo_bits": "ZipCacheOptions",
    "zipcache_hi_fraction": "ZipCacheOptions",
    "zipcache_group_size": "ZipCacheOptions",
    "zipcache_quantize_values": "ZipCacheOptions",
    "snap_dtype": "SnapKVOptions",
    "snap_batched_scoring": "SnapKVOptions",
    "snap_backend": "SnapKVOptions",
    "snap_budget": "SnapKVOptions",
    "snap_obs_window": "SnapKVOptions",
    "snap_n_sink": "SnapKVOptions",
    "stream_n_sink": "StreamingLLMOptions",
    "stream_window_size": "StreamingLLMOptions",
    "h2o_budget": "H2OOptions",
    "h2o_n_sink": "H2OOptions",
    "h2o_rope_base": "H2OOptions",
    "h2o_grace": "H2OOptions",
    "h2o_decay": "H2OOptions",
    "tova_budget": "TOVAOptions",
    "tova_n_sink": "TOVAOptions",
    "tova_backend": "TOVAOptions",
    "pyramid_budget": "PyramidKVOptions",
    "pyramid_backend": "PyramidKVOptions",
    "pyramid_n_sink": "PyramidKVOptions",
    "pyramid_beta": "PyramidKVOptions",
    "pyramid_resolved_budget": "PyramidKVOptions",
    "squeeze_budget": "SqueezeAttentionOptions",
    "squeeze_n_sink": "SqueezeAttentionOptions",
    "squeeze_strength": "SqueezeAttentionOptions",
    "squeeze_resolved_budget": "SqueezeAttentionOptions",
    "chunkkv_budget": "ChunkKVOptions",
    "chunkkv_chunk_size": "ChunkKVOptions",
    "chunkkv_n_sink": "ChunkKVOptions",
    "chunkkv_score": "ChunkKVOptions",
    "chunkkv_reuse_layers": "ChunkKVOptions",
    "cam_budget": "CaMOptions",
    "cam_n_sink": "CaMOptions",
    "cam_merge": "CaMOptions",
    "cam_merge_keys": "CaMOptions",
    "cam_merge_gate": "CaMOptions",
    "xkv_group_size": "XKVOptions",
    "xkv_rank": "XKVOptions",
    "xkv_energy_threshold": "XKVOptions",
    "xkv_latent_bits": "XKVOptions",
    "xkv_group_quant_size": "XKVOptions",
    "xkv_max_ctx": "XKVOptions",
    "nsn_bits": "NSNQuantOptions",
    "nsn_residual_length": "NSNQuantOptions",
    "nsn_codebook_size": "NSNQuantOptions",
    "nsn_subvector_dim": "NSNQuantOptions",
    "nsn_seed": "NSNQuantOptions",
    "nsn_max_ctx": "NSNQuantOptions",
    "knorm_budget": "L2NormOptions",
    "knorm_n_sink": "L2NormOptions",
    "knorm_recent": "L2NormOptions",
    "knorm_keep": "L2NormOptions",
    "skvq_bits_key": "SKVQOptions",
    "skvq_bits_value": "SKVQOptions",
    "skvq_group_size": "SKVQOptions",
    "skvq_window": "SKVQOptions",
    "skvq_n_sink": "SKVQOptions",
    "skvq_reorder": "SKVQOptions",
    "skvq_clip_search": "SKVQOptions",
    "skvq_clip_alpha": "SKVQOptions",
    "skvq_max_ctx": "SKVQOptions",
    "qfilters_budget": "QFiltersOptions",
    "qfilters_n_sink": "QFiltersOptions",
    "qfilters_recent": "QFiltersOptions",
    "qfilters_calib_tokens": "QFiltersOptions",
    "qfilters_sign": "QFiltersOptions",
    "qfilters_min_retention": "QFiltersOptions",
    "qfilters_on_low_retention": "QFiltersOptions",
    "keyformer_budget": "KeyformerOptions",
    "keyformer_n_sink": "KeyformerOptions",
    "keyformer_recent": "KeyformerOptions",
    "keyformer_tau": "KeyformerOptions",
    "keyformer_tau_init": "KeyformerOptions",
    "keyformer_tau_end": "KeyformerOptions",
    "keyformer_anneal_steps": "KeyformerOptions",
    "keyformer_rope_base": "KeyformerOptions",
    "keyformer_seed": "KeyformerOptions",
    "morphkv_budget": "MorphKVOptions",
    "morphkv_n_sink": "MorphKVOptions",
    "morphkv_window": "MorphKVOptions",
    "kvzip_budget": "KVzipOptions",
    "kvzip_n_sink": "KVzipOptions",
    "kvzip_probe": "KVzipOptions",
    "kvtc_bit_budget": "KVTCOptions",
    "kvtc_bit_choices": "KVTCOptions",
    "kvtc_beta": "KVTCOptions",
    "curdkv_budget": "CurDKVOptions",
    "curdkv_n_sink": "CurDKVOptions",
    "curdkv_rank_cap": "CurDKVOptions",
    "curdkv_rope_base": "CurDKVOptions",
    "nestedkv_budget": "NestedKVOptions",
    "nestedkv_n_sink": "NestedKVOptions",
    "nestedkv_window": "NestedKVOptions",
    "nestedkv_beta": "NestedKVOptions",
    "nestedkv_tau": "NestedKVOptions",
    "nestedkv_kappa": "NestedKVOptions",
    "nestedkv_safeguard_alpha": "NestedKVOptions",
    "amc_k_high": "AMCOptions",
    "amc_k_mid": "AMCOptions",
    "amc_use_query_saliency": "AMCOptions",
    "amc_query_alpha": "AMCOptions",
    "amc_adaptive_thresholds": "AMCOptions",
    "amc_threshold_window": "AMCOptions",
    "amc_gamma": "AMCOptions",
    "amc_calib_variance": "AMCOptions",
    "amc_group_size": "AMCOptions",
    "a2ats_codebook_bits": "A2ATSOptions",
    "a2ats_sub_dim": "A2ATSOptions",
    "a2ats_window": "A2ATSOptions",
    "a2ats_b": "A2ATSOptions",
    "a2ats_use_query_aware": "A2ATSOptions",
    "a2ats_beta": "A2ATSOptions",
    "a2ats_retrieval_fraction": "A2ATSOptions",
    "a2ats_rope_base": "A2ATSOptions",
    "a2ats_rope_scaling": "A2ATSOptions",
    "a2ats_query_h": "A2ATSOptions",
    "a2ats_codebook": "A2ATSOptions",
    "anchorkv_theta": "AnchorKVOptions",
    "anchorkv_window": "AnchorKVOptions",
    "anchorkv_rho": "AnchorKVOptions",
    "anchorkv_anchor_frac": "AnchorKVOptions",
    "anchorkv_residual_bits": "AnchorKVOptions",
    "anchorkv_seed": "AnchorKVOptions",
    "rocketkv_compression_ratio": "RocketKVOptions",
    "rocketkv_page_size": "RocketKVOptions",
    "rocketkv_head_topk1": "RocketKVOptions",
    "rocketkv_obs_window": "RocketKVOptions",
    "rocketkv_n_sink": "RocketKVOptions",
    "age_recent_boundary": "AgeTieredKVOptions",
    "age_mid_boundary": "AgeTieredKVOptions",
    "age_bits_recent": "AgeTieredKVOptions",
    "age_bits_mid": "AgeTieredKVOptions",
    "age_bits_old": "AgeTieredKVOptions",
    "age_group_size": "AgeTieredKVOptions",
    "spectral_key_d_eff": "SpectralQuantOptions",
    "spectral_val_d_eff": "SpectralQuantOptions",
    "spectral_apply_qjl": "SpectralQuantOptions",
    "spectral_model_name": "SpectralQuantOptions",
}


def _resolve_head_dim(layer: Any, args: Any) -> int | None:
    """Resolve a layer's attention head_dim, or None if it has no attention.

    Checks ``layer.self_attn``/``layer.attn`` first (covers models that carry
    a per-layer ``head_dim``, e.g. after GQA/MQA reshaping), then falls back
    to the model-level ``args.head_dim`` or ``hidden_size // num_attention_heads``.
    Returns None for non-attention layers (MoE gates, recurrent/linear-attention
    slots, etc.) so callers can route those to a fallback cache.
    """
    attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
    if attn is None:
        return None
    hd = getattr(attn, "head_dim", None)
    if hd is None and args is not None:
        hd = getattr(args, "head_dim", None) or (args.hidden_size // args.num_attention_heads)
    return hd


@dataclass
class KVCacheConfig:
    """Configuration for a KVCache instance.

    Attributes:
        method: Quantisation algorithm.
        head_dim: Attention head dimension (d).
        bit_width_inlier: Bit-width for inlier channels. Either a single int
            applied uniformly across all layers, OR a ``list[int]`` of length
            ``n_layers`` for per-layer RateQuant-style allocation. When passed
            as a list, ``KVCacheBuilder.for_model()`` consumes element ``i``
            for layer ``i``; ``KVCacheFactory.create()`` requires an int.
        bit_width_outlier: Bit-width for outlier channels (None → same as inlier).
        jl_dim: JL projection dimension m. ``None`` means ``m = head_dim`` for QJL, which is
            cheap but noisy (score correlation ~0.64 at d=128 vs ~0.88 at m=4d); raise it
            when attention quality matters. See #774.
        n_outlier_channels: Number of outlier channels to detect.
        seed: Random seed.
        dtype: MLX dtype for computations.
        capacity: Maximum tokens to store (None → unlimited).
        sliding_window: If set, wrap cache with sliding-window eviction.
        store: ArtifactStore to load precomputed artifacts from.
        observers: List of QuantizationObserver instances.
        options: Method-specific option dataclass from
            :mod:`veloxquant_mlx.cache.options` (e.g. ``H2OOptions``,
            ``SnapKVOptions``), grouping the flat per-method fields below
            (``h2o_budget``, ``snap_budget``, ...) into one small object per
            method. Preferred over setting the flat fields directly (#420):
            values from ``options`` populate the matching flat fields at
            construction time (see ``__post_init__``), so every existing
            cache class -- which reads the flat fields via
            ``getattr(config, "h2o_budget", 512)`` -- keeps working
            unchanged. Setting a flat per-method field directly still works
            but emits a ``DeprecationWarning`` naming its ``options``
            replacement.
    """

    method: MethodName = "turboquant_rvq"
    head_dim: int = 128
    bit_width_inlier: int | list = 2
    bit_width_outlier: int | None = None
    jl_dim: int | None = None
    n_outlier_channels: int | None = None
    n_calib_tokens: int | None = None
    enable_vectorized_attend: bool = True
    enable_outlier_two_stream: bool = False
    enable_fused_query_dot: bool = False
    seed: int = 42
    dtype: Any = None
    capacity: int | None = None
    sliding_window: int | None = None
    store: ArtifactStore | None = None
    observers: list = field(default_factory=list)
    options: object | None = None
    # --- VecInfer-specific configuration -------------------------------
    key_sub_dim: int = 4
    value_sub_dim: int = 8
    key_codebook_bits: int = 12
    value_codebook_bits: int = 8
    residual_length: int = 128
    # --- KIVI configuration (asymmetric group quantization) ------------
    kivi_group_size: int = 32  # min/max group size (KIVI default 32)
    # method="kivi" only: store the quantized region as packed codes instead of
    # writing rounded fp16 back (KIVIPackedKVCache).  Same output bit for bit,
    # less resident cache memory, slower decode.
    kivi_packed_storage: bool = False
    # method="kivi" only (#1059): subtract the analytical softmax bias induced
    # by RTN key quantization (Tuncer et al., 2026, arXiv:2605.26266).
    # Requires patch_mlx_lm_for_fused_sdpa() during mlx_lm model calls so the
    # SDPA dispatcher queries cache.attention_bias(queries, scale).
    kivi_bias_correction: bool = False
    kivi_bias_correction_mode: Literal["taylor", "exact"] = "taylor"
    # --- SVDq configuration (sub-2-bit key compression via offline SVD) --
    svdq_rank: int | None = None  # explicit rank; None → energy threshold
    svdq_energy_threshold: float = 0.95  # fraction of singular value energy to retain
    # 8-group per-group bit schedule (paper Eq. 6), most-significant group
    # first; 0 truncates that group entirely. Default is the paper's own
    # worked example, mean bit-width b̄ = 2.
    svdq_bit_schedule: tuple[int, ...] = (8, 4, 2, 1, 1, 0, 0, 0)
    svdq_group_size: int = 32  # group size for latent quantization
    # --- Kitty configuration (dynamic channel-wise mixed-precision) ------
    kitty_hi_fraction: float = 0.25  # fraction of channels routed to hi_bit
    kitty_hi_bit: int = 4  # bits for high-variance channels
    kitty_lo_bit: int = 2  # bits for low-variance channels
    kitty_group_size: int = 32  # group size for channel quantization
    # --- AdaKV-proxy configuration (per-head adaptive bit allocation) ----
    # NOTE: target must lie strictly inside (lo_bit, hi_bit) for per-head
    # adaptation to be possible at all — at either endpoint the budget forces a
    # uniform allocation (equivalent to plain KIVI). Default 2.5, not 2.0.
    adakv_target_avg_bits: float = 2.5  # global average bits/element target
    adakv_lo_bit: int = 2  # minimum bits any head can get
    adakv_mid_bit: int = 3  # middle tier (set == hi for a 2-tier set)
    adakv_hi_bit: int = 4  # maximum bits any head can get
    adakv_group_size: int = 32  # group size for per-head quantization
    adakv_update_interval: int = 1  # recompute allocation every N tokens (1 = every step)
    adakv_importance: str = "norm_variance"  # "norm_variance" | "attention_entropy"
    adakv_obs_window: int = 32  # obs-window size for attention_entropy
    # --- XQuant configuration (cross-layer KV cache reuse) ---------------
    xquant_group_size: int = 2  # layers per anchor/reuse group (2 = pairs)
    xquant_base_bits: int = 2  # anchor quantizer bit-width
    # Reuse-layer correction residual. 0 (pure reuse) assumes adjacent layers'
    # K/V are highly correlated, which measured ~0 (sometimes negative) cosine
    # similarity on real models -- pure reuse then reproduces incoherent output
    # even at near-lossless xquant_base_bits (VeloxQuant-MLX#380). 4 is the
    # validated floor (test_uncorrelated_residual_recovers): sufficient to
    # recover coherent generation without correlation, at a modest byte cost.
    xquant_residual_bits: int = 4
    xquant_group_quant_size: int = 32  # token group size for quantization
    xquant_max_ctx: int = 8192  # coordinator per-group token budget
    # --- KVQuant-NUQ configuration (non-uniform datatype + outlier isolation) -
    kvquant_bits: int = 3  # base NUQ bit-width
    kvquant_outlier_fraction: float = 0.01  # top-magnitude fraction kept fp16 (0 = pure NUQ)
    kvquant_group_size: int = 32  # group size for per-channel/per-token fitting
    kvquant_lloyd_iters: int = 8  # Lloyd-Max iterations for level fitting
    kvquant_refit_interval: int = 0  # refit levels every N decode steps (0 = freeze prefill)
    kvquant_n_sink: int = 1  # leading attention-sink tokens kept fp16 (paper §3.5; 0 = off)
    # --- PALU configuration (true-latent low-rank K *and* V) -------------
    palu_rank: int | None = None  # explicit latent rank; None → energy threshold
    palu_energy_threshold: float = 0.90  # singular-value energy to retain
    palu_n_head_groups: int = 4  # group-head low-rank: heads share a projection
    palu_hi_bit: int = 4  # mixed-bit: top latent channels
    palu_lo_bit: int = 2  # mixed-bit: remaining latent channels
    palu_hi_fraction: float = 0.25  # fraction of latent channels at hi_bit
    palu_group_size: int = 32  # token group size for latent quantization
    palu_quantize_values: bool = True  # low-rank + mixed-bit values too (False = LR-only)
    palu_min_fit_rows: int = (
        0  # hold rows raw until this many arrive, then fit once (0 = fit on the first call)
    )
    # --- CacheGen configuration (entropy-coded byte model over group quant) ----
    cachegen_bits: int = 4  # base group-quant bit-width (shallowest layer group)
    cachegen_group_size: int = 32  # token group size
    cachegen_use_delta: bool = True  # token-delta transform before entropy coding
    cachegen_per_channel: bool = True  # group entropy estimate by channel (§5.1.3)
    cachegen_layer_groups: int = 3  # number of layer-depth groups for the bit schedule
    cachegen_resolved_bits: int | None = (
        None  # per-layer bit-width injected by for_model (None → uniform cachegen_bits)
    )
    # --- MiniCache configuration (cross-layer depth-dimension SLERP merge) -----
    minicache_start_frac: float = 0.5  # depth fraction below which layers are never merged
    minicache_group_size: int = 2  # layers per merge group (2 = pairs)
    minicache_retention_threshold: float = 0.9  # cosine below which a token pair is kept unmerged
    minicache_slerp_t: float = 0.5  # SLERP interpolation factor
    minicache_max_ctx: int = 8192  # coordinator per-group token budget
    # --- GEAR configuration (error-feedback: residual low-rank + sparse outliers) ---
    gear_bits: int = 2  # ultra-low base bit-width
    gear_rank: int | None = None  # residual low-rank; None → energy threshold
    gear_energy_threshold: float = 0.90  # residual singular-value energy to retain
    gear_sparse_fraction: float = 0.01  # top-|residual| fraction kept exact (0 = pure low-rank)
    gear_group_size: int = 32  # base group-quant token group size
    gear_quantize_values: bool = True  # apply GEAR to values too (False = keys only)
    # --- ZipCache-adapted configuration (saliency-adaptive per-token mixed-precision) ---
    zipcache_hi_bits: int = 4  # bit-width for salient (high-norm) tokens
    zipcache_lo_bits: int = 2  # bit-width for non-salient tokens
    zipcache_hi_fraction: float = 0.20  # fraction of tokens routed to hi_bits
    zipcache_group_size: int = 32  # token group size for min/max quantization
    zipcache_quantize_values: bool = True  # apply mixed-precision to values too
    # --- SnapKV-adapted configuration (prefill observation-window token eviction) ---
    snap_dtype: str = "auto"  # auto preserves BF16; float16 forces legacy storage
    snap_batched_scoring: bool = True  # default since near-tie selection parity was verified; see docs/SNAPKV_METAL_FINDINGS.md
    snap_backend: str = "auto"  # auto | mlx | metal (experimental) | reference
    snap_budget: int = 512  # max tokens retained after prefill eviction
    snap_obs_window: int = 32  # trailing key rows used as proxy queries
    snap_n_sink: int = 4  # initial positions always kept (attention sinks)
    # --- StreamingLLM-adapted configuration (sink + recency-window structural eviction) ---
    stream_n_sink: int = 4  # initial token positions frozen as attention sinks
    stream_window_size: int = 512  # FIFO capacity for recent tokens
    # --- H2O-adapted configuration (cumulative attention-mass heavy-hitter eviction) ---
    h2o_budget: int = 512  # max tokens kept at any time (sinks + non-sinks)
    h2o_n_sink: int = 4  # initial positions protected from eviction (attention sinks)
    h2o_rope_base: float = 10000.0  # RoPE base for post-eviction position remap; match the model
    h2o_grace: int = 16  # most-recent tokens protected from eviction; fixes the early-token freeze
    h2o_decay: float = (
        0.98  # per-step multiplicative decay on existing scores; fixes score staleness
    )
    # --- TOVA-adapted configuration (current-step attention-weight eviction, memoryless) ---
    tova_budget: int = 512  # max tokens kept at any time (sinks + non-sinks)
    tova_n_sink: int = 4  # initial positions protected from eviction (attention sinks)
    tova_backend: str = "auto"  # auto | mlx | metal | reference (parity/benchmarking)
    # --- PyramidKV-adapted configuration (layer-adaptive budget attention-mass eviction) ---
    pyramid_budget: int = 512  # AVERAGE per-layer budget (uniform-H2O baseline)
    pyramid_backend: str = "reference"  # reference | mlx | metal | auto (MLX)
    pyramid_n_sink: int = 4  # initial positions protected from eviction (attention sinks)
    pyramid_beta: float = 2.0  # pyramid steepness: 1.0 = flat (== H2O), larger = steeper taper
    pyramid_resolved_budget: int | None = (
        None  # per-layer budget injected by for_model (None → uniform)
    )
    # --- SqueezeAttention-adapted configuration (2D layer×token data-driven budget eviction) ---
    squeeze_budget: int = 512  # AVERAGE per-layer budget (uniform-H2O baseline)
    squeeze_n_sink: int = 4  # initial positions protected from eviction (attention sinks)
    squeeze_strength: float = (
        1.0  # reallocation strength: 0.0 = uniform (== H2O), 1.0 = full inverse-concentration
    )
    squeeze_resolved_budget: int | None = (
        None  # explicit per-layer budget override (None → coordinator supplies it)
    )
    # --- ChunkKV-adapted configuration (chunk-level / semantic-block eviction) ---
    chunkkv_budget: int = 512  # max tokens kept per layer (sinks included)
    chunkkv_chunk_size: int = 8  # eviction granularity C; 1 == H2O bit-for-bit
    chunkkv_n_sink: int = 4  # initial positions protected from eviction (attention sinks)
    chunkkv_score: str = (
        "attn_mass"  # chunk-importance proxy: "attn_mass" (H2O scorer) | "key_norm"
    )
    chunkkv_reuse_layers: int = 1  # Algorithm 2: layers per reuse block; 1 = disabled
    # --- CaM-adapted configuration (cache merging — merge evicted tokens, not drop) ---
    cam_budget: int = 512  # max tokens kept per layer (sinks included)
    cam_n_sink: int = 4  # initial positions protected from eviction (attention sinks)
    cam_merge: str = (
        "sim_weighted"  # merge rule: "sim_weighted" | "mean" | "drop" (drop == H2O bit-for-bit)
    )
    cam_merge_keys: bool = False  # merge keys too (values are always merged)
    cam_merge_gate: bool = True  # Eq. 14 Bernoulli merge gate (False = unconditional merge, the paper's ablated config)
    # --- xKV configuration (cross-layer shared-subspace key compression) -
    xkv_group_size: int = 2  # layers per shared-subspace group (2 = pairs)
    xkv_rank: int | None = None  # explicit shared rank; None → energy threshold
    xkv_energy_threshold: float = 0.95  # fraction of singular value energy to retain
    xkv_latent_bits: int = 4  # single-bit-width latent quantization
    xkv_group_quant_size: int = 32  # token group size for latent quantization
    xkv_max_ctx: int = 8192  # coordinator per-group token budget
    # --- NSNQuant configuration (calibration-free universal-codebook VQ) -
    nsn_bits: int = 2  # 2 = sign mask + index, 1 = index only
    nsn_residual_length: int = 64  # fp16 chunk buffer; paper suggests 128 for 1-bit
    nsn_codebook_size: int = 256  # centroids (256 → uint8 indices)
    nsn_subvector_dim: int = 8  # VQ subvector dimension (paper: 8)
    nsn_seed: int = 1234  # codebook RNG seed (synthetic Gaussian)
    nsn_max_ctx: int = 8192  # per-layer token budget
    # --- L2Norm-adapted configuration (intrinsic key-norm eviction) ------
    knorm_budget: int = 512  # max tokens kept (incl. sinks)
    knorm_n_sink: int = 4  # leading positions never evicted
    knorm_recent: int = 0  # trailing protected window (0 = paper-faithful)
    knorm_keep: str = "low"  # "low" = paper finding; "high" = inverted ablation
    # --- SKVQ-adapted configuration (sliding-window reorder + clip quant) -
    skvq_bits_key: int = 4  # key code bit-width (paper: 2; 2-bit per-token keys fail, see docs)
    skvq_bits_value: int = 4  # value code bit-width (paper: 1.5; we ship integer bits)
    skvq_group_size: int = 32  # channels per quant group (per-token groups)
    skvq_window: int = 128  # fp16 sliding window == flush chunk size (paper: ~128)
    skvq_n_sink: int = 5  # leading tokens restored to fp16 (paper's filter: ~5)
    skvq_reorder: bool = True  # channel reordering (False = identity ablation)
    skvq_clip_search: bool = True  # per-group clip-factor grid search at flush time
    skvq_clip_alpha: float = 1.0  # fixed clip factor when search is off
    skvq_max_ctx: int | None = None  # optional per-layer token cap (None = unlimited)
    # --- Q-Filters-adapted configuration (query-agnostic projection eviction) -
    qfilters_budget: int = 512  # max tokens kept (incl. sinks)
    qfilters_n_sink: int = 4  # leading positions never evicted
    qfilters_recent: int = 0  # trailing protected window (extension, off)
    qfilters_calib_tokens: int = 128  # tokens observed before the filter freezes
    qfilters_sign: int = 1  # +1 = paper direction; -1 = inverted ablation
    # Retention floor: below qfilters_budget / tokens_seen < this, generation
    # quality is unverified for the caller's prompt shape. A benchmark swept
    # across qfilters_budget on a real long-context prompt (see the
    # "qwen3-8b-qfilters-budget-sweep" post in docs-site/blog) found a sharp
    # coherence cliff between ~80% and ~92% retention, not a gradual slope —
    # everything from 23% to 80% retained produced the same fully-repeated,
    # non-language output. 0.9 sits just above where that run recovered
    # coherence; it is a warning threshold from one measured prompt/model,
    # not a proven universal safe point (see qfilters_on_low_retention below).
    qfilters_min_retention: float | None = 0.9
    # What to do the first time retention drops below qfilters_min_retention:
    #   "warn"   (default) — emit one warnings.warn(), keep running.
    #   "raise"  — raise ValueError instead of silently returning degraded text.
    #   "ignore" — no check at all (also skipped when qfilters_min_retention=None).
    qfilters_on_low_retention: Literal["warn", "raise", "ignore"] = "warn"
    # --- Keyformer-adapted configuration (Gumbel-regularized eviction) --
    keyformer_budget: int = 512  # max tokens kept (incl. sinks)
    keyformer_n_sink: int = 4  # leading positions never evicted
    keyformer_recent: int = 0  # trailing protected window (extension, off)
    keyformer_tau: float | None = (
        None  # constant-temperature alias; overrides tau_init/tau_end (disables annealing) if set
    )
    keyformer_tau_init: float = 1.0  # Gumbel temperature at pos=0 (paper default 1)
    keyformer_tau_end: float = 1.0  # Gumbel temperature once annealed (paper default 2)
    keyformer_anneal_steps: int = 0  # steps to ramp tau_init -> tau_end; 0 = constant temperature
    keyformer_rope_base: float = 10000.0  # RoPE base for post-eviction position remap
    keyformer_seed: int = 0  # base seed for the frozen per-position noise
    # --- MorphKV-adapted configuration (recent-window correlation retention) --
    morphkv_budget: int = 512  # max tokens kept (incl. sinks)
    morphkv_n_sink: int = 4  # leading positions never evicted
    morphkv_window: int = 8  # trailing recent-attention window; 1 = latest-token
    # --- KVzip-adapted configuration (context-reconstruction reliance eviction) --
    kvzip_budget: int = 512  # max tokens kept (incl. sinks)
    kvzip_n_sink: int = 4  # leading positions never evicted
    kvzip_probe: str = "context"  # reconstruction probe; "latest" == TOVA-adapted latest-token
    # --- KVTC-adapted configuration (local PCA + DP-optimal bit allocation + entropy coding) --
    kvtc_bit_budget: int = 512  # total bits per token across all components (K, V independently); default = 4 * head_dim(128)
    kvtc_bit_choices: tuple = (0, 1, 2, 3, 4, 6, 8)  # allowed per-component bit-widths (0 = drop)
    kvtc_beta: float = (
        3.5  # distortion decay constant D(v,b) = v * beta**(-b), shared with ratequant.py
    )
    # --- CurDKV-adapted configuration (value-aware leverage-score eviction) --
    curdkv_budget: int = 512  # max tokens kept at any time (sinks + non-sinks)
    curdkv_n_sink: int = 4  # initial positions protected from eviction (attention sinks)
    curdkv_rank_cap: int = 16  # SVD rank cap for leverage-score estimation
    curdkv_rope_base: float = 10000.0  # RoPE base for post-eviction position remap; match the model
    # --- NestedKV-adapted configuration (multi-scale ensembled prefill eviction; no verified venue) --
    nestedkv_budget: int = 512  # per-head-equivalent budget (total layer budget = this * n_heads)
    nestedkv_n_sink: int = 4  # initial positions protected from eviction (attention sinks)
    nestedkv_window: int = 64  # W, current-memory trailing window
    nestedkv_beta: float = 3.0  # head-adaptive blend temperature (paper Appendix A default)
    nestedkv_tau: float = 0.60  # surprise gate threshold (paper Appendix A default)
    nestedkv_kappa: float = 10.0  # surprise gate sharpness (paper Appendix A default)
    nestedkv_safeguard_alpha: float = (
        0.20  # per-head guaranteed-floor fraction (paper Appendix A default)
    )
    # --- AMC-adapted configuration (saliency-driven tiered rank+precision; no verified venue) --
    amc_k_high: float = 0.20  # top percentile -> High tier (rank/bits per Algorithm 1)
    amc_k_mid: float = 0.30  # next percentile -> Mid tier
    amc_use_query_saliency: bool = False  # Eq. 3 query-aware blend (off = pure magnitude, Eq. 1-2)
    amc_query_alpha: float = 0.5  # Eq. 3 balance coefficient (magnitude vs. query cosine)
    amc_adaptive_thresholds: bool = (
        False  # Eq. 4-5 sequence-adaptive closed-loop threshold adjustment
    )
    amc_threshold_window: int = 64  # trailing window size for closed-loop variance tracking
    amc_gamma: float = 0.1  # threshold attenuation scaling factor (Eq. 4-5)
    amc_calib_variance: float | None = (
        None  # offline calibration variance; required if amc_adaptive_thresholds=True
    )
    amc_group_size: int = 32  # token-axis group size for tier quantization
    # --- A2ATS-adapted configuration (windowed RoPE + query-aware VQ) --
    a2ats_codebook_bits: int = 8  # codebook size 2^bits
    a2ats_sub_dim: int = 8  # VQ sub-vector width
    a2ats_window: int = 128  # trailing exact-RoPE window w (positions)
    # constant far-token relative position b (Eq. 11); independent of w
    a2ats_b: int = 2048
    a2ats_use_query_aware: bool = True  # paper's primary reported path (default ON)
    a2ats_beta: float = 0.5  # query/reconstruction blend, in [0, 1]
    a2ats_retrieval_fraction: float = 0.20  # fraction of tokens routed to query-aware assignment
    a2ats_rope_base: float = 10000.0  # RoPE frequency base
    # model's rope_scaling dict (Llama 3.x needs it for exact de-rotation); None = plain RoPE
    a2ats_rope_scaling: Any = None
    # [sub_dim, sub_dim] query second-moment H (Eq. 10); enables the paper's Eq. 14 assignment
    a2ats_query_h: Any = None
    a2ats_codebook: Any = None  # mx.array | np.ndarray | None (random init if absent)
    # --- AnchorKV-adapted configuration (anchor-residual compression, no eviction; no verified venue) --
    anchorkv_theta: float = (
        0.05  # fraction of the uncompressed fp16 cache to retain (paper's single knob)
    )
    anchorkv_window: int = 32  # trailing positions always anchors + proxy observation queries
    anchorkv_rho: float = 0.7  # fraction of non-window anchor budget filled by attention score
    anchorkv_anchor_frac: float = (
        1.0 / 128.0
    )  # anchor budget k as a fraction of context length (paper: S/128)
    anchorkv_residual_bits: int = 2  # bits/coordinate for stored residuals
    anchorkv_seed: int = 42  # RNG seed for uniform anchor sampling + residual codec rotation
    # --- RocketKV-adapted configuration (two-stage: SnapKV eviction + hybrid sparse attention) --
    rocketkv_compression_ratio: float = (
        8.0  # overall target ratio c; drives the adaptive split (paper §3.6)
    )
    rocketkv_page_size: int | None = None  # HSA page size; None derives it from the adaptive split
    rocketkv_head_topk1: int | None = (
        None  # HSA head-dim channels kept; None derives it from the split
    )
    rocketkv_obs_window: int = 32  # stage-1 SnapKV observation window
    rocketkv_n_sink: int = 4  # stage-1 SnapKV sink tokens always kept
    # --- AgeTieredKV configuration (position/age-gated 3-tier precision, issue #256) --
    age_recent_boundary: int = 128  # age < this -> RECENT tier (age_bits_recent)
    age_mid_boundary: int = 1024  # age < this (and >= age_recent_boundary) -> MID tier
    age_bits_recent: int = 8  # bit-width for the newest tokens
    age_bits_mid: int = 4  # bit-width for mid-age tokens
    age_bits_old: int = 2  # bit-width for tokens older than age_mid_boundary
    age_group_size: int = 32  # token-axis group size for the shared min/max quantizer
    # --- KVSink-adapted sink protection (method="kivi_sink") -----------
    n_sink_tokens: int = 5  # top-k high-key-norm tokens kept fp16
    smooth_factors: Any = None  # mx.array | np.ndarray | None
    key_codebook: Any = None  # mx.array | np.ndarray | None
    value_codebook: Any = None  # mx.array | np.ndarray | None
    # --- SpectralQuant configuration (data-aware, calibration-based) ----
    spectral_key_d_eff: int = 4  # signal dimensions for keys (paper: ~4)
    spectral_val_d_eff: int = 50  # signal dimensions for values (paper: ~50)
    spectral_apply_qjl: bool = True  # apply QJL on signal dims only
    spectral_model_name: str = "model"  # identifier for rotation cache on disk
    # --- Metal kernel acceleration (Phase 1, 0.5.1+) -------------------
    # Three-state flag for VecInfer quantize/dequant Metal fast path:
    #   None  → auto-detect (use Metal if available, fall back silently)
    #   True  → require Metal; raise at cache-construction time if missing
    #   False → force pure-MLX path (debug / parity testing)
    use_metal_kernels: bool | None = None
    # --- Fused dequant+SDPA Metal kernel (Phase 2, 0.6.0+) -------------
    # When True (or auto-detected at None), the cache ALSO stashes K/V
    # codebook indices and exposes a fused_sdpa() method — but by default
    # (fused_sdpa_memory_bound=False) update_and_fetch still materializes
    # the standard fp16 K_hat/V_hat tensors too, so this alone does not
    # reduce live memory. See fused_sdpa_memory_bound below for the path
    # that actually skips fp16 materialization.
    #   None  → False today (opt-in; will flip to auto-detect later)
    #   True  → require, raise if Metal/shape unsupported
    #   False → run the standard dequant→SDPA path (current 0.5.x default)
    fused_sdpa: bool | None = False
    # Optional hard cap (in tokens) on the fused-path index buffers.  The
    # buffers grow geometrically as tokens arrive; None (default) means no
    # cap.  If a cap is set and a generation exceeds it, the cache raises
    # RuntimeError.
    fused_sdpa_max_ctx: int | None = None
    # When True (requires fused_sdpa=True), update_and_fetch skips fp16
    # K_hat/V_hat materialization entirely — this is the actual memory
    # reduction: the cache holds only uint32 codebook indices
    # (nbytes shrinks accordingly; verified: 128-dim/8-sub/8-bit codebook
    # gives 4x vs fp16). Trades this for per-step fused-kernel overhead
    # that is NOT amortized the way the standard path's dequant is, so it
    # is a genuine memory-vs-compute tradeoff, not a free win — opt in only
    # when the fp16 K_hat/V_hat buffer itself is the bottleneck (long
    # growing context, memory-constrained decode). REQUIRES
    # patch_mlx_lm_for_fused_sdpa() to already be active; the cache
    # constructor checks this and raises rather than silently returning
    # zero-valued attention output through an unpatched dispatcher.
    fused_sdpa_memory_bound: bool = False

    def __repr__(self) -> str:
        return (
            f"KVCacheConfig(method={self.method!r}, d={self.head_dim}, "
            f"b={self.bit_width_inlier}, seed={self.seed})"
        )

    def __post_init__(self) -> None:
        # Read-through: an `options` instance populates its matching flat
        # fields (e.g. H2OOptions.h2o_budget -> self.h2o_budget) unless the
        # flat field was passed explicitly to KVCacheConfig(...), so
        # KVCacheFactory/cache classes -- which read flat fields via
        # getattr(config, "h2o_budget", ...) -- see the options-supplied
        # values. "Explicit" means named in the constructor call (tracked by
        # _track_explicit_fields below), not "differs from the default": an
        # explicit value equal to the default still beats `options` (#662).
        if self.options is not None and dataclasses.is_dataclass(self.options):
            explicit = getattr(self, "_explicit_fields", frozenset())
            for opt_field in dataclasses_fields(self.options):
                flat_name = opt_field.name
                if flat_name not in _FIELD_TO_OPTIONS_CLASS or flat_name in explicit:
                    continue
                object.__setattr__(self, flat_name, getattr(self.options, opt_field.name))
        _warn_inlier_bits_ignored(self, getattr(self, "_explicit_fields", frozenset()))
        if self.method == "palu":
            # Reject bad palu_* values at config construction, not at
            # KVCacheFactory.create(). Scoped to method="palu": every config
            # carries the palu_* fields, and other methods never read them.
            from veloxquant_mlx.quantizers.palu import validate_palu_config

            validate_palu_config(self)
        if self.method == "gear":
            # Reject bad gear_* values here, at config construction, rather than
            # at KVCacheFactory.create(). Scoped to method="gear": every config
            # carries the gear_* fields, and other methods never read them.
            from veloxquant_mlx.quantizers.gear import validate_gear_config

            validate_gear_config(self)
        if self.method == "svdq":
            # Same early rejection for svdq_* values, scoped to method="svdq".
            from veloxquant_mlx.quantizers.svdq import validate_svdq_config

            validate_svdq_config(self)
        if self.method == "zipcache":
            # Same early rejection for zipcache_* values, scoped to method="zipcache".
            from veloxquant_mlx.quantizers.zipcache import validate_zipcache_config

            validate_zipcache_config(self)
        object.__setattr__(self, "_post_init_done", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_post_init_done", False) and name in _FIELD_TO_OPTIONS_CLASS:
            cls_name = _FIELD_TO_OPTIONS_CLASS[name]
            warnings.warn(
                f"KVCacheConfig.{name} is deprecated in favor of "
                f"veloxquant_mlx.cache.options.{cls_name} (pass it via "
                f"KVCacheConfig(options={cls_name}({name}=...))). The flat "
                f"field still works but will be removed in a future major "
                f"version (#420).",
                DeprecationWarning,
                stacklevel=2,
            )
        object.__setattr__(self, name, value)


def _warn_inlier_bits_ignored(config: KVCacheConfig, explicit: frozenset[str]) -> None:
    """Warn when the caller named ``bit_width_inlier`` for a method that ignores it (#901).

    ``dataclasses.replace`` (used by ``KVCacheBuilder.for_model``) names every
    init field, so an explicit set covering them all is an internal copy, not
    the caller asking for a bit-width.
    """
    if "bit_width_inlier" not in explicit or config.method in _INLIER_BITS_METHODS:
        return
    init_names = {f.name for f in dataclasses_fields(config) if f.init}
    if explicit >= init_names:
        return
    own = sorted(
        f.name
        for f in dataclasses_fields(config)
        if f.init and "bit" in f.name and f.name.startswith(f"{config.method}_")
    )
    hint = f"; this method's own bit-width field is {', '.join(own)}" if own else ""
    warnings.warn(
        f"KVCacheConfig(method={config.method!r}) ignores bit_width_inlier="
        f"{config.bit_width_inlier!r}: only {', '.join(sorted(_INLIER_BITS_METHODS))} "
        f"read it{hint} (#901).",
        UserWarning,
        stacklevel=5,
    )


def _track_explicit_fields(cls: type) -> type:
    """Record which fields the caller named, before ``__post_init__`` runs."""
    init = cls.__init__
    names = [f.name for f in dataclasses_fields(cls) if f.init]

    @functools.wraps(init)
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        object.__setattr__(self, "_explicit_fields", frozenset(names[: len(args)]) | kwargs.keys())
        init(self, *args, **kwargs)

    cls.__init__ = __init__  # type: ignore[method-assign]
    return cls


_track_explicit_fields(KVCacheConfig)


class KVCacheFactory:
    """Factory for creating KVCache instances from a KVCacheConfig."""

    @staticmethod
    def create(config: KVCacheConfig) -> KVCache | _MLXKVCache:
        """Instantiate a KVCache from the given configuration.

        Args:
            config: KVCacheConfig instance.

        Returns:
            Configured KVCache. The concrete type depends on config.method:
            STANDALONE_METHODS produce VeloxQuant's own KVCache (core.
            abstractions), every other method produces an mlx_lm.models.
            cache.KVCache subclass — see the STANDALONE_METHODS comment above.
        """
        from veloxquant_mlx.cache.sliding_window_cache import SlidingWindowKVCache

        b = config.bit_width_inlier
        if isinstance(b, list) and config.method != "vecinfer":
            raise QuantizerConfigError(
                "KVCacheFactory.create() requires bit_width_inlier to be a single int. "
                "List-form bit_width_inlier (per-layer allocation) is consumed by "
                "KVCacheBuilder.for_model(), which dispatches to create() once per layer."
            )

        if config.observers:
            raise QuantizerConfigError(
                "KVCacheFactory.create() received a non-empty config.observers, "
                "but no cache implementation emits QuantizationEvent -- observers "
                "are stored and never iterated, so they would silently see zero "
                "events (:issue:633). Remove `observers` from KVCacheConfig until "
                "event emission is wired into the cache's hot path."
            )
        if config.bit_width_outlier is not None:
            raise QuantizerConfigError(
                "KVCacheFactory.create() received config.bit_width_outlier="
                f"{config.bit_width_outlier!r}, but no cache implementation reads "
                "this field -- outlier bit-width is currently hardcoded per method "
                "(:issue:633). Remove `bit_width_outlier` from KVCacheConfig; it "
                "has no effect."
            )

        entry = _CACHE_CLASS_BY_METHOD.get(config.method)
        if entry is None:
            choices = ", ".join(_CACHE_CLASS_BY_METHOD)
            raise QuantizerConfigError(
                f"KVCacheFactory: unknown method '{config.method}'. Choices: {choices}."
            )
        module_name, class_name = entry
        if config.kivi_packed_storage:
            if config.method != "kivi":
                raise QuantizerConfigError(
                    "KVCacheFactory: kivi_packed_storage=True is only supported for "
                    f"method='kivi', not {config.method!r}."
                )
            module_name, class_name = _KIVI_PACKED_CLASS
        if config.kivi_bias_correction and config.method != "kivi":
            raise QuantizerConfigError(
                "KVCacheFactory: kivi_bias_correction=True is only supported for "
                f"method='kivi', not {config.method!r}."
            )
        cache_cls = getattr(importlib.import_module(module_name), class_name)
        cache: KVCache | _MLXKVCache = cache_cls(config)

        if config.sliding_window is not None:
            if config.method not in STANDALONE_METHODS:
                raise QuantizerConfigError(
                    f"KVCacheFactory: sliding_window is only compatible with "
                    f"standalone methods (see STANDALONE_METHODS: "
                    f"{sorted(STANDALONE_METHODS)}) — method {config.method!r} "
                    f"produces a cache implementing mlx_lm.models.cache.KVCache's "
                    f"update_and_fetch protocol, not VeloxQuant's own "
                    f"append_key/append_value/attend interface that "
                    f"SlidingWindowKVCache wraps, so the result would have "
                    f"neither method working. Drop sliding_window for this "
                    f"method — several mlx_lm-protocol methods (h2o, tova, "
                    f"streaming_llm, snapkv, etc.) already implement their own "
                    f"budget/window-based eviction."
                )
            # config.method in STANDALONE_METHODS (checked above) guarantees cache
            # is core.abstractions.KVCache here, not mlx_lm's — see the
            # STANDALONE_METHODS comment. mypy can't follow that string-keyed
            # narrowing across the union.
            cache = SlidingWindowKVCache(cast(KVCache, cache), window_size=config.sliding_window)

        return cache


class KVCacheBuilder:
    """Fluent builder for KVCache construction with validation.

    Example::

        cache = (
            KVCacheBuilder()
            .with_method("turboquant_prod")
            .with_head_dim(128)
            .with_bit_width(inlier=2, outlier=3)
            .with_jl_dim(128)
            .with_seed(42)
            .build()
        )
    """

    def __init__(self) -> None:
        self._config = KVCacheConfig()

    def with_method(self, method: str) -> KVCacheBuilder:
        """Set the quantisation method.

        Args:
            method: One of 'turboquant_prod', 'turboquant_mse', 'polar', 'qjl'.
        """
        self._config.method = method  # type: ignore[assignment]
        return self

    def with_head_dim(self, d: int) -> KVCacheBuilder:
        """Set the attention head dimension.

        Args:
            d: Head dimension (must be a power of 2).
        """
        self._config.head_dim = d
        return self

    def with_bit_width(self, inlier, outlier: int | None = None) -> KVCacheBuilder:
        """Set bit-width(s).

        Args:
            inlier: Bit-width for inlier channels. Either an int (uniform across
                all layers) or a list[int] of length n_layers for RateQuant-style
                per-layer allocation. When a list is supplied, this builder
                must be consumed via ``KVCacheBuilder.for_model(model, config)``;
                direct ``.build()`` rejects the list.
            outlier: Bit-width for outlier channels (defaults to inlier if None).
        """
        self._config.bit_width_inlier = inlier
        self._config.bit_width_outlier = outlier
        return self

    def with_jl_dim(self, m: int) -> KVCacheBuilder:
        """Set the JL projection dimension.

        Args:
            m: Must be <= head_dim.
        """
        self._config.jl_dim = m
        return self

    def with_n_outlier_channels(self, n: int) -> KVCacheBuilder:
        """Set the number of outlier channels to detect.

        Args:
            n: Must be < head_dim.
        """
        self._config.n_outlier_channels = n
        return self

    def with_n_calib_tokens(self, n: int) -> KVCacheBuilder:
        """Set calibration token count for outlier activation."""
        self._config.n_calib_tokens = n
        return self

    def with_vectorized_attend(self, enabled: bool = True) -> KVCacheBuilder:
        """Enable vectorized packed-key unpack in attend()."""
        self._config.enable_vectorized_attend = enabled
        return self

    def with_outlier_two_stream(self, enabled: bool = True) -> KVCacheBuilder:
        """Enable outlier/inlier split cache after calibration."""
        self._config.enable_outlier_two_stream = enabled
        return self

    def with_fused_query_dot(self, enabled: bool = True) -> KVCacheBuilder:
        """Enable fused rotated-query + codebook-dot path."""
        self._config.enable_fused_query_dot = enabled
        return self

    def with_seed(self, seed: int) -> KVCacheBuilder:
        """Set the random seed.

        Args:
            seed: Integer seed.
        """
        self._config.seed = seed
        return self

    def with_precision(self, dtype: Any) -> KVCacheBuilder:
        """Set the compute dtype.

        Args:
            dtype: MLX dtype (e.g. mx.float16).
        """
        self._config.dtype = dtype
        return self

    def with_capacity(self, max_tokens: int) -> KVCacheBuilder:
        """Set the maximum number of tokens to store.

        Args:
            max_tokens: Positive integer.
        """
        self._config.capacity = max_tokens
        return self

    def with_artifact_store(self, store: ArtifactStore) -> KVCacheBuilder:
        """Provide an ArtifactStore for loading precomputed artifacts.

        Args:
            store: ArtifactStore instance.
        """
        self._config.store = store
        return self

    def with_observer(self, observer: QuantizationObserver) -> KVCacheBuilder:
        """Attach a QuantizationObserver.

        Args:
            observer: Observer instance.
        """
        self._config.observers.append(observer)
        return self

    def with_sliding_window(self, window_size: int) -> KVCacheBuilder:
        """Wrap the cache with a sliding-window eviction policy.

        Args:
            window_size: Number of tokens to keep.
        """
        self._config.sliding_window = window_size
        return self

    def build(self) -> KVCache | _MLXKVCache:
        """Validate the configuration and construct the KVCache.

        Returns:
            Configured KVCache instance.

        Raises:
            QuantizerConfigError: If any validation check fails.
        """
        cfg = self._config
        d = cfg.head_dim

        if not (d >= 1 and (d & (d - 1)) == 0):
            raise QuantizerConfigError(f"KVCacheBuilder: head_dim={d} must be a power of 2.")
        if isinstance(cfg.bit_width_inlier, list):
            if not cfg.bit_width_inlier:
                raise QuantizerConfigError(
                    "KVCacheBuilder: bit_width_inlier list must not be empty."
                )
            if not all(isinstance(b, int) and b >= 1 for b in cfg.bit_width_inlier):
                raise QuantizerConfigError(
                    "KVCacheBuilder: every element of bit_width_inlier must be an int >= 1."
                )
        elif cfg.bit_width_inlier < 1:
            raise QuantizerConfigError(
                f"KVCacheBuilder: bit_width_inlier={cfg.bit_width_inlier} must be >= 1."
            )
        if cfg.jl_dim is not None and cfg.jl_dim > d:
            raise QuantizerConfigError(
                f"KVCacheBuilder: jl_dim={cfg.jl_dim} must be <= head_dim={d}."
            )
        if cfg.n_outlier_channels is not None and cfg.n_outlier_channels >= d:
            raise QuantizerConfigError(
                f"KVCacheBuilder: n_outlier_channels={cfg.n_outlier_channels} "
                f"must be < head_dim={d}."
            )
        if cfg.n_calib_tokens is not None and cfg.n_calib_tokens < 1:
            raise QuantizerConfigError(
                f"KVCacheBuilder: n_calib_tokens={cfg.n_calib_tokens} must be >= 1."
            )

        from veloxquant_mlx.metal._warmup import warmup_for_config

        cache = KVCacheFactory.create(cfg)
        warmup_for_config(cfg)
        return cache

    @staticmethod
    def for_model(model, config: KVCacheConfig) -> list:
        """Build one KVCache per language-model layer, sized per-layer.

        Works for text-only and VLM models (Qwen2-VL, Qwen3-VL, Mistral, etc.).
        Layers without a self_attn attribute (MoE gates, etc.) fall back to a
        standard fp16 KVCache so the list length always matches model.layers.

        Per-layer bit-widths (RateQuant)
        --------------------------------
        If ``config.bit_width_inlier`` is a ``list[int]``, element ``i`` is
        used for layer ``i``. The list length must equal the number of
        attention-bearing layers (layers without self_attn are skipped from
        the count). This lets RateQuant-style mixed-precision allocations
        be passed through the standard API without manual cache wiring.

        Args:
            model: Loaded mlx_lm model instance.
            config: KVCacheConfig specifying method, bit_width_inlier, seed, etc.
                    head_dim is overridden per-layer.

        Returns:
            List of KVCache instances, one per language-model layer.

        Raises:
            QuantizerConfigError: If ``config.method`` is a standalone method
                (see :data:`STANDALONE_METHODS`) that does not implement the
                mlx_lm KVCache serving contract.
        """
        if config.method in STANDALONE_METHODS:
            raise QuantizerConfigError(
                f"KVCacheBuilder.for_model: method {config.method!r} is a standalone "
                f"method — its cache class implements VeloxQuant's own KVCache "
                f"interface, not mlx_lm.models.cache.KVCache, so it cannot serve "
                f"mlx_lm.generate() traffic and will fail deep inside generation "
                f"rather than here. Use it directly via KVCacheFactory.create() / "
                f"KVCacheBuilder.build() for standalone/research use instead, or "
                f"pick a serving-compatible method (see the method library's "
                f"'standalone' tag: https://github.com/rajveer43/VeloxQuant-MLX#method-library)."
            )

        from mlx_lm.models.cache import KVCache as _FallbackCache

        _PlainKVCache = _FallbackCache

        # Qwen2-VL exposes model.layers directly; text models expose model.model.layers
        layers = getattr(model, "layers", None) or model.model.layers

        # Hybrid-attention models (Qwen3.6 / qwen3_5, qwen3_next, Mamba hybrids)
        # interleave real attention layers with linear/recurrent ones, and the
        # non-attention slots need the model's OWN cache type -- qwen3_5's
        # GatedDeltaNet does `cache[0] = ...`, which a plain mlx_lm KVCache does
        # not support (no __setitem__), and its TextModel calls make_mask() on
        # the slot at ssm_idx, which a KVCache answers with the wrong signature.
        # Both raise TypeError deep inside generation rather than here. Ask the
        # model what it wants for each slot and reuse that for anything we do
        # not quantize; fall back to a plain KVCache only when the model offers
        # no usable make_cache.
        # Look up make_cache on the class (walking the MRO), not the instance:
        # patch_model_kv_cache/patch_vlm_kv_cache install their own make_cache
        # as an *instance* attribute on an already-patched model, and an
        # instance-attribute getattr would find that hook and call back into
        # this same for_model(), recursing until Python's recursion limit is
        # hit (VeloxQuant-MLX#505). The probe's purpose is to discover the
        # model architecture's own native cache (e.g. qwen3_next.py's,
        # mamba2.py's), never whatever was most recently monkeypatched onto
        # the instance, so skipping instance attributes is also correct, not
        # just a recursion workaround.
        _native: list = []
        _native_fn = None
        for _klass in type(model).__mro__:
            _candidate = _klass.__dict__.get("make_cache")
            if _candidate is not None:
                _native_fn = _candidate.__get__(model, type(model))
                break
        if callable(_native_fn):
            try:
                built = _native_fn()
                if isinstance(built, list) and len(built) == len(layers):
                    _native = built
            except Exception as exc:  # pragma: no cover - model-specific constructors
                # Kept broad rather than narrowed to TypeError (the two known
                # hybrid-attention cases above): make_cache() runs arbitrary
                # model code across every mlx_lm architecture, and an
                # unanticipated model could just as plausibly raise
                # AttributeError/KeyError/IndexError from its own config
                # access. Swallowing unconditionally previously made a novel
                # failure indistinguishable from the two documented ones;
                # warn so it is visible without turning it into a hard
                # failure (fallback path below is still correct either way).
                warnings.warn(
                    f"KVCacheBuilder.for_model: {type(model).__name__}.make_cache() "
                    f"raised {type(exc).__name__}: {exc}. Falling back to a plain "
                    f"KVCache for any unquantized layer; recurrent/linear-attention "
                    f"layers on this model may not behave correctly.",
                    stacklevel=2,
                )
                _native = []

        def _fallback_for(i: int):
            """Cache for a layer VeloxQuant does not quantize.

            Returns the model's native cache object for slot ``i`` when one is
            available (preserving recurrent/linear-attention state types), else
            a plain fp16 KVCache so the list length always matches the layers.
            """
            return _native[i] if i < len(_native) else _PlainKVCache()

        # VLM wrappers (Qwen2-VL) have model.args.text_config only;
        # real attention config lives in model.language_model.args
        args = getattr(model, "args", None)
        if args is not None and not hasattr(args, "hidden_size"):
            lm = getattr(model, "language_model", None)
            if lm is not None:
                args = getattr(lm, "args", args)

        # Resolve per-layer bit-width policy
        b_spec = config.bit_width_inlier
        if isinstance(b_spec, list):
            # Count attention-bearing layers up-front for validation
            n_attn = sum(
                1
                for L in layers
                if (getattr(L, "self_attn", None) or getattr(L, "attn", None)) is not None
            )
            if len(b_spec) != n_attn:
                raise QuantizerConfigError(
                    f"KVCacheBuilder.for_model: bit_width_inlier is a list of "
                    f"length {len(b_spec)}, but model has {n_attn} attention "
                    f"layers. The list must have one entry per attention layer."
                )

        # --- XQuant: cross-layer reuse needs a shared coordinator + roles ----
        if config.method == "xquant":
            return KVCacheBuilder._build_xquant(layers, args, config, _FallbackCache)

        # --- MiniCache: cross-layer merge needs a shared coordinator + roles --
        if config.method == "minicache":
            return KVCacheBuilder._build_minicache(layers, args, config, _FallbackCache)

        # --- PyramidKV: per-layer budget schedule injected at build time -------
        if config.method == "pyramidkv":
            return KVCacheBuilder._build_pyramidkv(layers, args, config, _FallbackCache)

        # --- CacheGen: per-layer bit-width schedule injected at build time -----
        if config.method == "cachegen":
            return KVCacheBuilder._build_cachegen(layers, args, config, _FallbackCache)

        # --- SqueezeAttention: shared coordinator re-budgets after prefill -----
        if config.method == "squeeze":
            return KVCacheBuilder._build_squeeze(layers, args, config, _FallbackCache)

        # --- xKV: cross-layer shared-subspace SVD needs a shared coordinator --
        if config.method == "xkv":
            return KVCacheBuilder._build_xkv(layers, args, config, _FallbackCache)

        # --- ChunkKV: layer-wise index reuse needs a shared coordinator -------
        if config.method == "chunkkv" and config.chunkkv_reuse_layers > 1:
            return KVCacheBuilder._build_chunkkv(layers, args, config, _FallbackCache)

        from veloxquant_mlx.metal._warmup import warmup_for_config

        caches = []
        attn_idx = 0  # index into b_spec, advances only for attention layers
        warmed_keys: set = set()
        for i, layer in enumerate(layers):
            hd = _resolve_head_dim(layer, args)
            if hd is None:
                caches.append(_fallback_for(i))
                continue
            layer_b = b_spec[attn_idx] if isinstance(b_spec, list) else b_spec
            # Preserve every method-specific field (svdq_*, kitty_*, kvquant_*,
            # palu_*, …) from the user's config and override only the per-layer
            # head_dim / bit-width / seed.  Reconstructing the dataclass field by
            # field (as the old code did) silently dropped method hyperparameters.
            layer_cfg = dataclasses_replace(
                config,
                head_dim=hd,
                bit_width_inlier=layer_b,
                seed=config.seed + i,
                store=config.store,
            )
            # Warm each distinct (head_dim, bit_width) combo once rather than
            # per layer — most models use the same head_dim across layers, so
            # this usually compiles a single kernel variant for the whole model.
            warm_key = (hd, layer_b if not isinstance(layer_b, list) else tuple(layer_b))
            if warm_key not in warmed_keys:
                warmup_for_config(layer_cfg)
                warmed_keys.add(warm_key)
            caches.append(KVCacheFactory.create(layer_cfg))
            attn_idx += 1
        return caches

    @staticmethod
    def _build_reader_counts(roles: list[tuple[str, int]], reader_role: str) -> dict[int, int]:
        """Count readers per group for a coordinator's anchor/primary-and-reuse
        role assignment.

        A group's published entry (anchor/primary) is consumed by every
        ``reader_role`` layer in that group before the coordinator can
        reclaim it (#79/#80). Every group is seeded at 0 first so a trailing
        or standalone group (no reuse/merge partners) doesn't fall through to
        some other group's reader count.
        """
        n_readers_by_group: dict[int, int] = {group_id: 0 for _, group_id in roles}
        for role, group_id in roles:
            if role == reader_role:
                n_readers_by_group[group_id] += 1
        return n_readers_by_group

    @staticmethod
    def _build_xquant(layers, args, config: KVCacheConfig, fallback_cls) -> list:
        """Build one shared XQuantCoordinator and role-assigned caches per layer.

        Anchor/reuse roles are assigned over *attention-bearing* layers only, so
        non-attention layers (MoE gates, etc.) get a plain fallback cache and do
        not consume a group slot.
        """
        from veloxquant_mlx.cache.xquant_cache import XQuantKVCache
        from veloxquant_mlx.cache.xquant_coordinator import XQuantCoordinator
        from veloxquant_mlx.quantizers.xquant import pair_layers

        attn_layer_idx = [i for i, L in enumerate(layers) if _resolve_head_dim(L, args) is not None]
        roles = pair_layers(len(attn_layer_idx), config.xquant_group_size)
        coordinator = XQuantCoordinator(max_ctx=config.xquant_max_ctx)

        role_by_layer: dict[int, tuple[str, int]] = {
            attn_layer_idx[k]: roles[k] for k in range(len(attn_layer_idx))
        }
        n_readers_by_group = KVCacheBuilder._build_reader_counts(roles, "reuse")

        caches = []
        for i, layer in enumerate(layers):
            hd = _resolve_head_dim(layer, args)
            if hd is None:
                caches.append(fallback_cls())
                continue
            role, group_id = role_by_layer[i]
            layer_cfg = KVCacheConfig(
                method="xquant",
                head_dim=hd,
                seed=config.seed + i,
                xquant_group_size=config.xquant_group_size,
                xquant_base_bits=config.xquant_base_bits,
                xquant_residual_bits=config.xquant_residual_bits,
                xquant_group_quant_size=config.xquant_group_quant_size,
                xquant_max_ctx=config.xquant_max_ctx,
            )
            caches.append(
                XQuantKVCache(
                    layer_cfg,
                    role=role,
                    group_id=group_id,
                    coordinator=coordinator,
                    n_readers=n_readers_by_group[group_id],
                )
            )
        return caches

    @staticmethod
    def _build_xkv(layers, args, config: KVCacheConfig, fallback_cls) -> list:
        """Build one shared XKVCoordinator and member/group-assigned caches
        per layer.

        Members are assigned over *attention-bearing* layers only, in fixed
        contiguous groups of ``xkv_group_size`` (a trailing partial group is
        still valid, with a smaller ``n_members``), so non-attention layers
        (MoE gates, etc.) get a plain fallback cache and do not consume a
        group slot.
        """
        from veloxquant_mlx.cache.xkv_cache import XKVCache
        from veloxquant_mlx.cache.xkv_coordinator import XKVCoordinator
        from veloxquant_mlx.quantizers.xkv import pair_layers_grouped

        attn_layer_idx = [i for i, L in enumerate(layers) if _resolve_head_dim(L, args) is not None]
        roles = pair_layers_grouped(len(attn_layer_idx), config.xkv_group_size)
        coordinator = XKVCoordinator(max_ctx=config.xkv_max_ctx)

        role_by_layer: dict[int, tuple[int, int, int]] = {
            attn_layer_idx[k]: roles[k] for k in range(len(attn_layer_idx))
        }

        caches = []
        for i, layer in enumerate(layers):
            hd = _resolve_head_dim(layer, args)
            if hd is None:
                caches.append(fallback_cls())
                continue
            member_idx, group_id, n_members = role_by_layer[i]
            layer_cfg = KVCacheConfig(
                method="xkv",
                head_dim=hd,
                seed=config.seed + i,
                xkv_group_size=config.xkv_group_size,
                xkv_rank=config.xkv_rank,
                xkv_energy_threshold=config.xkv_energy_threshold,
                xkv_latent_bits=config.xkv_latent_bits,
                xkv_group_quant_size=config.xkv_group_quant_size,
                xkv_max_ctx=config.xkv_max_ctx,
            )
            caches.append(
                XKVCache(
                    layer_cfg,
                    member_idx=member_idx,
                    group_id=group_id,
                    n_members=n_members,
                    coordinator=coordinator,
                )
            )
        return caches

    @staticmethod
    def _build_minicache(layers, args, config: KVCacheConfig, fallback_cls) -> list:
        """Build one shared MiniCacheCoordinator and role-assigned caches per layer.

        Primary/merge roles are assigned over *attention-bearing* layers only,
        and only middle-to-deep layers (>= ``minicache_start_frac`` of depth) are
        eligible for merging — earlier layers are standalone primaries.
        """
        from veloxquant_mlx.cache.minicache_cache import MiniCacheKVCache
        from veloxquant_mlx.cache.minicache_coordinator import MiniCacheCoordinator
        from veloxquant_mlx.quantizers.minicache import pair_layers_depth

        attn_layer_idx = [i for i, L in enumerate(layers) if _resolve_head_dim(L, args) is not None]
        roles = pair_layers_depth(
            len(attn_layer_idx),
            start_frac=config.minicache_start_frac,
            group_size=config.minicache_group_size,
        )
        coordinator = MiniCacheCoordinator(max_ctx=config.minicache_max_ctx)

        role_by_layer: dict[int, tuple[str, int]] = {
            attn_layer_idx[k]: roles[k] for k in range(len(attn_layer_idx))
        }
        n_readers_by_group = KVCacheBuilder._build_reader_counts(roles, "merge")

        caches = []
        for i, layer in enumerate(layers):
            hd = _resolve_head_dim(layer, args)
            if hd is None:
                caches.append(fallback_cls())
                continue
            role, group_id = role_by_layer[i]
            layer_cfg = KVCacheConfig(
                method="minicache",
                head_dim=hd,
                seed=config.seed + i,
                minicache_start_frac=config.minicache_start_frac,
                minicache_group_size=config.minicache_group_size,
                minicache_retention_threshold=config.minicache_retention_threshold,
                minicache_slerp_t=config.minicache_slerp_t,
                minicache_max_ctx=config.minicache_max_ctx,
            )
            caches.append(
                MiniCacheKVCache(
                    layer_cfg,
                    role=role,
                    group_id=group_id,
                    coordinator=coordinator,
                    n_readers=n_readers_by_group[group_id],
                )
            )
        return caches

    @staticmethod
    def _build_pyramidkv(layers, args, config: KVCacheConfig, fallback_cls) -> list:
        """Build per-layer PyramidKV caches with a pyramid budget schedule.

        The pyramid budget is allocated over *attention-bearing* layers only
        (large budget early, small budget deep, mean == ``pyramid_budget``).
        Each attention layer receives its own resolved budget via
        ``pyramid_resolved_budget``; no runtime coordinator is needed.
        """
        from veloxquant_mlx.cache.pyramidkv_cache import PyramidKVCache
        from veloxquant_mlx.quantizers.pyramidkv import pyramid_budgets

        attn_layer_idx = [i for i, L in enumerate(layers) if _resolve_head_dim(L, args) is not None]
        schedule = pyramid_budgets(
            n_layers=len(attn_layer_idx),
            avg_budget=config.pyramid_budget,
            n_sink=config.pyramid_n_sink,
            beta=config.pyramid_beta,
        )
        budget_by_layer: dict[int, int] = {
            attn_layer_idx[k]: schedule[k] for k in range(len(attn_layer_idx))
        }

        caches = []
        for i, layer in enumerate(layers):
            hd = _resolve_head_dim(layer, args)
            if hd is None:
                caches.append(fallback_cls())
                continue
            layer_cfg = dataclasses_replace(
                config,
                head_dim=hd,
                seed=config.seed + i,
                store=config.store,
                pyramid_resolved_budget=budget_by_layer[i],
            )
            caches.append(PyramidKVCache(layer_cfg))
        return caches

    @staticmethod
    def _build_cachegen(layers, args, config: KVCacheConfig, fallback_cls) -> list:
        """Build per-layer CacheGen caches with a layer-wise bit-width schedule.

        Implements the paper's layer-sensitivity observation (§5.1.2/§5.2):
        output quality is more sensitive to precision loss in shallow layers
        than in deep ones, so shallow layers get ``cachegen_bits`` and deeper
        layer groups get progressively fewer bits (``layer_group_bits``). Each
        attention layer receives its own resolved bit-width via
        ``cachegen_resolved_bits``; no runtime coordinator is needed.
        """
        from veloxquant_mlx.cache.cachegen_cache import CacheGenKVCache
        from veloxquant_mlx.quantizers.cachegen import layer_group_bits

        attn_layer_idx = [i for i, L in enumerate(layers) if _resolve_head_dim(L, args) is not None]
        schedule = layer_group_bits(
            n_layers=len(attn_layer_idx),
            base_bits=config.cachegen_bits,
            n_groups=config.cachegen_layer_groups,
        )
        bits_by_layer: dict[int, int] = {
            attn_layer_idx[k]: schedule[k] for k in range(len(attn_layer_idx))
        }

        caches = []
        for i, layer in enumerate(layers):
            hd = _resolve_head_dim(layer, args)
            if hd is None:
                caches.append(fallback_cls())
                continue
            layer_cfg = dataclasses_replace(
                config,
                head_dim=hd,
                seed=config.seed + i,
                store=config.store,
                cachegen_resolved_bits=bits_by_layer[i],
            )
            caches.append(CacheGenKVCache(layer_cfg))
        return caches

    @staticmethod
    def _build_squeeze(layers, args, config: KVCacheConfig, fallback_cls) -> list:
        """Build one shared SqueezeCoordinator and per-layer SqueezeAttention caches.

        Every attention-bearing layer shares one coordinator. During prefill each
        layer reports its measured concentration; once all have reported, the
        coordinator computes the data-driven budget schedule (``squeeze_budgets``)
        and each layer pulls its resolved budget. ``squeeze_strength=0.0`` yields a
        uniform schedule (reduces to H2O). Non-attention layers get a plain
        fallback cache and do not report.
        """
        from veloxquant_mlx.cache.squeeze_cache import SqueezeAttentionCache
        from veloxquant_mlx.cache.squeeze_coordinator import SqueezeCoordinator

        attn_layer_idx = [i for i, L in enumerate(layers) if _resolve_head_dim(L, args) is not None]
        coordinator = SqueezeCoordinator(
            n_layers=len(attn_layer_idx),
            avg_budget=config.squeeze_budget,
            n_sink=config.squeeze_n_sink,
            strength=config.squeeze_strength,
        )

        caches = []
        for i, layer in enumerate(layers):
            hd = _resolve_head_dim(layer, args)
            if hd is None:
                caches.append(fallback_cls())
                continue
            layer_cfg = dataclasses_replace(
                config,
                head_dim=hd,
                seed=config.seed + i,
                store=config.store,
            )
            caches.append(SqueezeAttentionCache(layer_cfg, layer_id=i, coordinator=coordinator))
        return caches

    @staticmethod
    def _build_chunkkv(layers, args, config: KVCacheConfig, fallback_cls) -> list:
        """Build per-layer ChunkKV caches sharing a layer-wise index-reuse coordinator.

        Implements the paper's Algorithm 2: attention-bearing layers are grouped
        into consecutive blocks of ``chunkkv_reuse_layers``; the leader of each
        block runs its own eviction and publishes the kept-token positions every
        step, and the remaining layers in the block reuse those positions instead
        of scoring and evicting independently. Layer ids passed to the coordinator
        are indices into the attention-bearing layer sequence (0, 1, 2, ...), not
        raw model layer indices, so blocks are contiguous even when non-attention
        layers are interleaved.
        """
        from veloxquant_mlx.cache.chunkkv_cache import ChunkKVCache
        from veloxquant_mlx.cache.chunkkv_coordinator import ChunkKVIndexReuseCoordinator

        attn_layer_idx = [i for i, L in enumerate(layers) if _resolve_head_dim(L, args) is not None]
        coordinator = ChunkKVIndexReuseCoordinator(
            n_layers=len(attn_layer_idx),
            reuse_layers=config.chunkkv_reuse_layers,
        )

        caches = []
        attn_pos = 0  # 0-based index among attention-bearing layers only
        for i, layer in enumerate(layers):
            hd = _resolve_head_dim(layer, args)
            if hd is None:
                caches.append(fallback_cls())
                continue
            layer_cfg = dataclasses_replace(
                config,
                head_dim=hd,
                seed=config.seed + i,
                store=config.store,
            )
            caches.append(ChunkKVCache(layer_cfg, layer_id=attn_pos, coordinator=coordinator))
            attn_pos += 1
        return caches

    def __repr__(self) -> str:
        return f"KVCacheBuilder(config={self._config!r})"
