"""Tiny causal-attention KV contract; no model weights or third-party packages.

This is a B=1, one-head, d=1 teaching model. It checks state/position
equivalence, not the numerical behavior of Qwen or a production cache.

Run: python tiny_cache_contract.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import exp


def project(token: int, position: int) -> tuple[float, float, float]:
    """Deterministic Q, K, V projections with an explicit position dependency."""
    q = 0.07 * (token + 1) + 0.03 * position
    k = 0.11 * (token + 1) - 0.02 * position
    v = 0.13 * (token + 1) + 0.05 * position
    return q, k, v


def attend(q: float, keys: list[float], values: list[float]) -> float:
    assert keys and len(keys) == len(values)
    scores = [q * k for k in keys]
    maximum = max(scores)
    weights = [exp(s - maximum) for s in scores]
    total = sum(weights)
    return sum(w * v for w, v in zip(weights, values)) / total


def full_recompute_last(ids: list[int]) -> float:
    """Reference: recompute all K/V for the visible prefix."""
    if not ids:
        raise ValueError("prefix must be nonempty")
    projected = [project(token, pos) for pos, token in enumerate(ids)]
    q = projected[-1][0]
    return attend(q, [x[1] for x in projected], [x[2] for x in projected])


@dataclass
class TinyKVCache:
    ids: list[int] = field(default_factory=list)
    keys: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

    def append_and_attend(self, token: int, position: int) -> float:
        if position != len(self.ids):
            raise ValueError(f"position {position} != next cache slot {len(self.ids)}")
        q, k, v = project(token, position)
        self.ids.append(token)
        self.keys.append(k)
        self.values.append(v)
        return attend(q, self.keys, self.values)

    def rollback(self, committed_length: int) -> None:
        if not 0 <= committed_length <= len(self.ids):
            raise ValueError("invalid committed length")
        del self.ids[committed_length:]
        del self.keys[committed_length:]
        del self.values[committed_length:]

    def reset(self) -> None:
        self.rollback(0)


def check_equivalence() -> None:
    for ids in ([2], [2, 3, 5, 7], [10, 1, 10, 1, 9]):
        cache = TinyKVCache()
        for position, token in enumerate(ids):
            cached = cache.append_and_attend(token, position)
            reference = full_recompute_last(list(ids[:position + 1]))
            assert abs(cached - reference) < 1e-12, (ids, position)
        assert len(cache.keys) == len(cache.values) == len(ids)


def check_position_and_reset() -> None:
    cache = TinyKVCache()
    cache.append_and_attend(2, 0)
    try:
        cache.append_and_attend(3, 0)  # A decode step must not restart at 0.
    except ValueError:
        pass
    else:
        raise AssertionError("non-contiguous position was accepted")
    cache.reset()
    assert cache.ids == cache.keys == cache.values == []
    assert abs(cache.append_and_attend(8, 0) - full_recompute_last([8])) < 1e-12


def check_speculative_rollback() -> None:
    cache = TinyKVCache()
    for token in [2, 3]:
        cache.append_and_attend(token, len(cache.ids))
    committed_before_draft = len(cache.ids)
    for token in [4, 5, 6]:
        cache.append_and_attend(token, len(cache.ids))
    accepted = 1
    cache.rollback(committed_before_draft + accepted)
    assert cache.ids == [2, 3, 4]
    replacement = 9  # Token chosen at the first rejected position.
    cached = cache.append_and_attend(replacement, len(cache.ids))
    assert abs(cached - full_recompute_last([2, 3, 4, 9])) < 1e-12
    assert cache.ids == [2, 3, 4, 9]


if __name__ == "__main__":
    check_equivalence()
    check_position_and_reset()
    check_speculative_rollback()
    print("PASS: full recompute == cached attention; position/reset/rollback contracts hold")
