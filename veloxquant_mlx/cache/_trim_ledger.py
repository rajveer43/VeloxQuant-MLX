"""Per-update byte-counter ledger so ``trim()`` can roll accounting back.

Caches whose ``compressed_*_bytes`` / ``fp16_*_bytes`` counters are *cumulative
sums of per-update charges* (CacheGen, MiniCache, XQuant) cannot recompute the
bill for the surviving tokens from the stored tensors, because the charge for an
update depends on how that update was batched (entropy of the call's code stream,
group-param rounding, merge/retain split). Instead they log each update's
counter deltas here, and ``trim()`` takes the newest entries back out.

* A trim that lands on an update boundary (the server's prefix-reuse pattern:
  prefill, decode, trim the decoded tokens) restores the counters **exactly** to
  what a cache fed only the kept updates would report.
* A trim that cuts through an update removes that update's charge pro rata. This
  is exact for the fp16 counters (linear in tokens) and an approximation for the
  compressed counters, which are group-rounded (#1032).
"""

from __future__ import annotations


class TrimLedger:
    """Stack of ``(n_tokens, deltas)`` records, one per ``update_and_fetch``."""

    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: list[tuple[int, list[int]]] = []

    def record(self, n_tokens: int, deltas: tuple[int, ...]) -> None:
        """Log one update's token count and per-counter byte deltas."""
        if n_tokens > 0:
            self._entries.append((int(n_tokens), [int(d) for d in deltas]))

    def pop(self, n_tokens: int, n_counters: int) -> list[int]:
        """Remove the newest ``n_tokens`` tokens; return the counter amounts to subtract.

        Whole updates are returned exactly; a partially trimmed update gives up
        ``round(delta * taken / span)`` of each counter and keeps the remainder,
        so what is later popped never exceeds what was recorded.
        """
        out = [0] * n_counters
        remaining = max(int(n_tokens), 0)
        while remaining > 0 and self._entries:
            span, deltas = self._entries[-1]
            take = min(span, remaining)
            if take == span:
                share = deltas
                self._entries.pop()
            else:
                share = [round(d * take / span) for d in deltas]
                self._entries[-1] = (
                    span - take,
                    [d - s for d, s in zip(deltas, share, strict=True)],
                )
            for i, s in enumerate(share):
                out[i] += s
            remaining -= take
        return out

    def clear(self) -> None:
        """Forget every logged update."""
        self._entries.clear()
