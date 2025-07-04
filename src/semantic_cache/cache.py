"""Two-tier exact and semantic LLM prompt cache with LRU and TTL eviction."""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from .embed import cosine, embed_prompt
from .models import CacheEntry, CacheError, CacheLookup, CacheStats


def normalize_prompt(prompt: str) -> str:
    return " ".join(prompt.strip().split())


def _hash_key(normalized_prompt: str, namespace: str) -> str:
    return hashlib.sha256(f"{namespace}::{normalized_prompt}".encode()).hexdigest()


class SemanticCache:
    """Two-tier exact + semantic cache bounded by max_entries and ttl_sec."""

    def __init__(
        self,
        max_entries: int = 256,
        similarity_threshold: float = 0.85,
        ttl_sec: float | None = 3600.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_entries <= 0:
            raise CacheError("max_entries must be positive")
        if not (0.0 <= similarity_threshold <= 1.0):
            raise CacheError("similarity_threshold must be in [0.0, 1.0]")
        if ttl_sec is not None and ttl_sec <= 0:
            raise CacheError("ttl_sec must be positive when provided")
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        self.ttl_sec = ttl_sec
        self._clock = clock or time.monotonic
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._exact_hits = 0
        self._semantic_hits = 0
        self._misses = 0
        self._evictions = 0
