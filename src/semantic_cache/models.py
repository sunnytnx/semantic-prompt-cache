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
