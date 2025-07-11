import pytest

from semantic_cache.cache import SemanticCache, normalize_prompt
from semantic_cache.models import CacheError


def test_exact_and_semantic_cache_hits() -> None:
    cache = SemanticCache(max_entries=8, similarity_threshold=0.72)
    cache.put("Explain BM25 term frequency weighting", "BM25 saturates term frequency.")
    exact = cache.get("Explain   BM25 term frequency weighting")
    assert exact.hit and exact.tier == "exact"

    sem = cache.get("Explain BM25 term frequency weightings")
    assert sem.hit and sem.tier == "semantic"

    miss = cache.get("Sourdough starter hydration ratio")
    assert not miss.hit and miss.tier == "miss"
    assert normalize_prompt(" a   b ") == "a b"


def test_lru_eviction_and_ttl_expiry() -> None:
    now = [0.0]
    cache = SemanticCache(max_entries=2, similarity_threshold=0.99, ttl_sec=10.0, clock=lambda: now[0])
    cache.put("first prompt", "r1")
    cache.put("second prompt", "r2")
    # Touch first so second becomes LRU
    assert cache.get("first prompt").hit
    cache.put("third prompt", "r3")
    st = cache.stats()
    assert st.evictions == 1
    assert not cache.get("second prompt").hit

    now[0] = 15.0
    assert cache.stats().size == 0
    with pytest.raises(CacheError):
        SemanticCache(max_entries=0)
