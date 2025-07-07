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

    def _purge_expired(self) -> None:
        if self.ttl_sec is None:
            return
        now = self._clock()
        expired = [k for k, v in self._entries.items() if (now - v.created_at) >= self.ttl_sec]
        for k in expired:
            del self._entries[k]

    def put(self, prompt: str, response: str, namespace: str = "default") -> str:
        self._purge_expired()
        norm = normalize_prompt(prompt)
        key = _hash_key(norm, namespace)
        entry = CacheEntry(
            key=key,
            prompt=norm,
            response=response,
            vector=embed_prompt(norm),
            created_at=self._clock(),
        )
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = entry
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self._evictions += 1
        return key

    def get(self, prompt: str, namespace: str = "default") -> CacheLookup:
        self._purge_expired()
        norm = normalize_prompt(prompt)
        key = _hash_key(norm, namespace)
        if key in self._entries:
            entry = self._entries[key]
            entry.hits += 1
            self._entries.move_to_end(key)
            self._exact_hits += 1
            return CacheLookup(hit=True, tier="exact", response=entry.response, similarity=1.0)

        q_vec = embed_prompt(norm)
        best_key: str | None = None
        best_sim = -1.0
        for k, entry in self._entries.items():
            sim = cosine(q_vec, entry.vector)
            if sim > best_sim:
                best_sim = sim
                best_key = k

        if best_key is not None and best_sim >= self.similarity_threshold:
            entry = self._entries[best_key]
            entry.hits += 1
            self._entries.move_to_end(best_key)
            self._semantic_hits += 1
            return CacheLookup(
                hit=True, tier="semantic", response=entry.response, similarity=round(best_sim, 4)
            )

        self._misses += 1
        return CacheLookup(hit=False, tier="miss", response=None, similarity=max(0.0, round(best_sim, 4)))

    def stats(self) -> CacheStats:
        self._purge_expired()
        return CacheStats(
            size=len(self._entries),
            exact_hits=self._exact_hits,
            semantic_hits=self._semantic_hits,
            misses=self._misses,
            evictions=self._evictions,
        )

    def save_json(self, path: str | Path) -> None:
        self._purge_expired()
        data = [
            {"key": e.key, "prompt": e.prompt, "response": e.response, "vector": e.vector}
            for e in self._entries.values()
        ]
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_json(self, path: str | Path) -> int:
        items = json.loads(Path(path).read_text(encoding="utf-8"))
        now = self._clock()
        for item in items:
            self._entries[item["key"]] = CacheEntry(
                key=item["key"],
                prompt=item["prompt"],
                response=item["response"],
                vector=item["vector"],
                created_at=now,
            )
        return len(items)
