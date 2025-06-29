"""Cache entry, lookup result, and hit-rate statistics models."""

from __future__ import annotations

from dataclasses import dataclass


class CacheError(ValueError):
    """Raised on invalid cache capacity, TTL, or similarity thresholds."""


@dataclass
class CacheEntry:
    key: str
    prompt: str
    response: str
    vector: list[float]
    created_at: float
    hits: int = 0


@dataclass(frozen=True)
class CacheLookup:
    hit: bool
    tier: str
    response: str | None
    similarity: float


@dataclass(frozen=True)
class CacheStats:
    size: int
    exact_hits: int
    semantic_hits: int
    misses: int
    evictions: int

    @property
    def hit_rate(self) -> float:
        total = self.exact_hits + self.semantic_hits + self.misses
        return round((self.exact_hits + self.semantic_hits) / total, 4) if total else 0.0
