"""Kitty KV cache wrapper — dynamic channel-wise mixed-precision key quantization.

Inspired by "Kitty: Plug-and-Play Continuous Batching with Dynamic Token
Selection" (arXiv:2511.18643, Nov 2025, unreviewed preprint). Documented as
"Kitty-adapted (VeloxQuant-MLX implementation)" — not a faithful port.

Design:
    Prefill (first call, S > 1):
        1. Compute per-channel variance of the incoming key batch K ∈ R^{S×D}.
        2. Rank channels by variance; route top-hi_fraction to hi_bit,
           remainder to lo_bit asymmetric group quantization.
        3. Reconstruct keys and store them in the input dtype.
        4. Accumulate per-sequence sums and sums of squares [B, H, D].

    Subsequent calls:
        1. Rank channels by the mean of the previous per-sequence variances
           for each head. A single-token call has no range to quantize.
        2. Update the statistics from the keys written to the cache.

    Values are left at fp16 throughout (Kitty is a key-only method).

Byte accounting:
    compressed_key_bytes — at effective avg_bits rate (no group-param overhead)
    fp16_key_bytes       — cost if stored as fp16 (for ratio)
    value_fp16_bytes     — values always fp16

Effective bit-width (default):
    avg_bits = 0.25×4 + 0.75×2 = 2.5 bits/element → 6.4× key bandwidth reduction
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import KVCache as _MLXKVCache

from veloxquant_mlx.core.exceptions import QuantizerConfigError
from veloxquant_mlx.quantizers.kitty import (
    compute_running_variance,
    hi_mask_from_variance_batched,
    quantize_mixed_channels_batched,
)


class KittyKVCache(_MLXKVCache):
    """KV cache implementing Kitty dynamic channel-wise mixed-precision compression.

    Args:
        config: :class:`KVCacheConfig`.  Fields consumed:
            ``head_dim`` (D),
            ``kitty_hi_fraction`` (float, default 0.25),
            ``kitty_hi_bit``      (int, default 4),
            ``kitty_lo_bit``      (int, default 2),
            ``kitty_group_size``  (int, default 32).
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        self._D: int = int(config.head_dim)
        self._hi_fraction: float = float(getattr(config, "kitty_hi_fraction", 0.25))
        if not 0.0 <= self._hi_fraction <= 1.0:
            raise QuantizerConfigError(
                f"kitty: kitty_hi_fraction must be in [0, 1], got {self._hi_fraction}"
            )
        self._hi_bit: int = int(getattr(config, "kitty_hi_bit", 4))
        self._lo_bit: int = int(getattr(config, "kitty_lo_bit", 2))
        self._group_size: int = int(getattr(config, "kitty_group_size", 32))

        # Keep each sequence separate until its channel variance is known.
        self._key_sum: mx.array | None = None  # [B, H, D] fp32
        self._key_sq_sum: mx.array | None = None  # [B, H, D] fp32
        self._n_keys: int = 0  # total tokens accumulated

        # Byte accounting
        self._compressed_key_bytes: int = 0
        self._fp16_key_bytes: int = 0
        self._value_fp16_bytes: int = 0
        # Token count of every update_and_fetch call still held, oldest first.
        # A single-token call is stored exactly and charged fp16 (see
        # _account_bytes), so trim() needs to know which rolled-back rows were
        # charged that way instead of at the mixed-precision rate.
        self._call_tokens: list[int] = []

    # ------------------------------------------------------------------
    # Core quantization
    # ------------------------------------------------------------------
    def _quantize_keys(self, keys: mx.array) -> mx.array:
        """Quantize keys [B, H, S, D] batched over B*H using current channel rankings.

        Uses per-head variance accumulated in self._key_sum / self._key_sq_sum.
        On first call (prefill), ranking is derived directly from the batch.
        Later calls share a per-head ranking derived from the stored keys.
        """
        B, H, S, D = keys.shape
        flat = keys.reshape(B * H, S, D)

        if self._n_keys == 0:
            # Prefill: rank from the batch itself, per (b,h) row.
            variance = mx.var(flat.astype(mx.float32), axis=1)  # [B*H, D]
        else:
            # Averaging keys before squaring cancels opposite fluctuations.
            # Pooling moments would also count differences between sequence means.
            per_seq = compute_running_variance(self._key_sum, self._key_sq_sum, self._n_keys)
            var_h = mx.mean(per_seq, axis=0)  # [H, D]
            variance = mx.broadcast_to(var_h[None, :, :], (B, H, D)).reshape(B * H, D)

        hi_mask = hi_mask_from_variance_batched(variance, self._hi_fraction)  # [B*H, D]
        out = quantize_mixed_channels_batched(
            flat,
            hi_mask,
            hi_bit=self._hi_bit,
            lo_bit=self._lo_bit,
            group_size=self._group_size,
        )
        return out.reshape(B, H, S, D)

    @staticmethod
    def _moments(keys: mx.array) -> tuple[mx.array, mx.array]:
        """Sum over tokens only, for both append and trim."""
        k32 = keys.astype(mx.float32)
        return mx.sum(k32, axis=2), mx.sum(k32 * k32, axis=2)

    def _ensure_sequence_moments(self) -> None:
        # Pre-change prompt caches store [H, D] moments of the batch mean.
        # Recover the lost batch dimension once, from the live prefix only.
        if self._key_sum is not None and self._key_sum.ndim == 2:
            assert self.keys is not None
            self._key_sum, self._key_sq_sum = self._moments(self.keys[:, :, : self.offset])
            mx.eval(self._key_sum, self._key_sq_sum)

    def _update_accumulators(self, keys: mx.array) -> None:
        """Update running key_sum and key_sq_sum from incoming keys [B, H, S, D]."""
        new_sum, new_sq_sum = self._moments(keys)
        mx.eval(new_sum, new_sq_sum)

        if self._key_sum is None:
            self._key_sum = new_sum
            self._key_sq_sum = new_sq_sum
        else:
            self._key_sum = self._key_sum + new_sum
            self._key_sq_sum = self._key_sq_sum + new_sq_sum
            mx.eval(self._key_sum, self._key_sq_sum)

        self._n_keys += keys.shape[2]

    # ------------------------------------------------------------------
    # mlx_lm protocol
    # ------------------------------------------------------------------
    def update_and_fetch(self, keys: mx.array, values: mx.array):
        """Rank key channels by running variance, mixed-bit quantize the top-hi_fraction at hi_bit and the rest at lo_bit; values pass through fp16 unchanged."""
        B, H, S, D = keys.shape

        self._ensure_sequence_moments()
        # trim() subtracts moments of the stored keys, including any dtype rounding.
        k_out = self._quantize_keys(keys).astype(keys.dtype)
        self._update_accumulators(k_out)

        self._account_bytes(B, H, S, D)
        return super().update_and_fetch(k_out, values)

    def _account_bytes(self, B: int, H: int, S: int, D: int) -> None:
        self._call_tokens.append(S)
        self._fp16_key_bytes += B * H * S * D * 2
        self._value_fp16_bytes += B * H * S * D * 2
        if S == 1:
            # Channels are grouped along the token axis, so a one-token call
            # puts one value in each group: min == max, scale 0, and the key
            # is reconstructed exactly. Charge what is held (fp16), not
            # mixed-precision codes plus a scale/zero pair per channel, which
            # would bill more than fp16 for a row that was never quantized
            # (same as GEAR, #770).
            self._compressed_key_bytes += B * H * D * 2
            return
        n_hi = max(1, int(D * self._hi_fraction))
        n_lo = D - n_hi

        def _channel_bytes(n_tokens: int, n_ch: int, b: int) -> int:
            code_bytes = math.ceil(n_tokens * n_ch * b / 8)
            n_groups = math.ceil(n_tokens / self._group_size)
            param_bytes = n_groups * n_ch * 2 * 2  # scale + zero, fp16
            return (code_bytes + param_bytes) * H * B

        self._compressed_key_bytes += _channel_bytes(S, n_hi, self._hi_bit) + _channel_bytes(
            S, n_lo, self._lo_bit
        )

    def _key_bytes_for(self, n_tokens: int, B: int, H: int) -> int:
        n_hi = max(1, int(self._D * self._hi_fraction))
        n_lo = self._D - n_hi

        def _channel_bytes(n_ch: int, b: int) -> int:
            code_bytes = math.ceil(n_tokens * n_ch * b / 8)
            param_bytes = math.ceil(n_tokens / self._group_size) * n_ch * 2 * 2
            return (code_bytes + param_bytes) * H * B

        return _channel_bytes(n_hi, self._hi_bit) + _channel_bytes(n_lo, self._lo_bit)

    def _rolled_back_key_bytes(self, n_tokens: int, B: int, H: int) -> int:
        """Key bytes charged for the newest ``n_tokens`` rows; consumes ``_call_tokens``.

        Single-token calls were charged fp16 (stored exactly), longer calls at
        the mixed-precision rate, so walk the call log from the newest call
        back instead of applying one formula to the whole range.
        """
        remaining, total = n_tokens, 0
        while remaining > 0 and self._call_tokens:
            span = self._call_tokens[-1]
            take = min(span, remaining)
            if span == 1:
                total += B * H * self._D * 2
            else:
                total += self._key_bytes_for(take, B, H)
            remaining -= take
            if take == span:
                self._call_tokens.pop()
            else:
                self._call_tokens[-1] = span - take
        if remaining > 0:
            # Rows with no logged call (cache populated outside update_and_fetch).
            total += self._key_bytes_for(remaining, B, H)
        return total

    def trim(self, n: int) -> int:
        """Drop the last ``n`` tokens and remove them from the running
        key statistics and byte accounting.

        The accumulators were fed the stored (quantized) keys, so the trimmed
        rows' contribution is recomputed from storage and subtracted. Byte
        accounting is rolled back per call (single-token calls were charged
        fp16, longer ones at the mixed-precision rate), so it can differ from
        a fresh cache by group-rounding at the seams.
        """
        old_offset = self.offset
        trimmed = min(old_offset, max(int(n), 0))
        if trimmed and self.keys is not None:
            gone = self.keys[..., old_offset - trimmed : old_offset, :]
            B, H = gone.shape[0], gone.shape[1]
            if self._n_keys - trimmed <= 0:
                self._key_sum = self._key_sq_sum = None
                self._n_keys = 0
            else:
                self._ensure_sequence_moments()
                gone_sum, gone_sq_sum = self._moments(gone)
                self._key_sum = self._key_sum - gone_sum
                self._key_sq_sum = self._key_sq_sum - gone_sq_sum
                mx.eval(self._key_sum, self._key_sq_sum)
                self._n_keys -= trimmed
            self._compressed_key_bytes = max(
                0, self._compressed_key_bytes - self._rolled_back_key_bytes(trimmed, B, H)
            )
            self._fp16_key_bytes = max(0, self._fp16_key_bytes - B * H * trimmed * self._D * 2)
            self._value_fp16_bytes = max(0, self._value_fp16_bytes - B * H * trimmed * self._D * 2)
        return super().trim(n)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def compressed_key_bytes(self) -> int:
        """Realized stored bytes for the compressed key cache (mixed-bit hi/lo channel codes + group params, all heads/batches)."""
        return self._compressed_key_bytes

    @property
    def fp16_key_bytes(self) -> int:
        """Hypothetical fp16 key cost if nothing were compressed."""
        return self._fp16_key_bytes

    @property
    def value_fp16_bytes(self) -> int:
        """Actual value cost — values are stored fp16 throughout (key-only method)."""
        return self._value_fp16_bytes

    @property
    def assigned_avg_bits(self) -> float:
        """Effective average bit-width per key element."""
        n_hi = max(1, int(self._D * self._hi_fraction))
        n_lo = self._D - n_hi
        return (n_hi * self._hi_bit + n_lo * self._lo_bit) / self._D

    @property
    def hi_fraction(self) -> float:
        """Configured fraction of channels (ranked by variance) routed to ``hi_bit``."""
        return self._hi_fraction

    @property
    def hi_bit(self) -> int:
        """Bit-width assigned to the top-``hi_fraction`` highest-variance channels."""
        return self._hi_bit

    @property
    def lo_bit(self) -> int:
        """Bit-width assigned to the remaining lower-variance channels."""
        return self._lo_bit

    @property
    def group_size(self) -> int:
        """Group size used for asymmetric group quantization scale/zero fitting."""
        return self._group_size


__all__ = ["KittyKVCache"]
