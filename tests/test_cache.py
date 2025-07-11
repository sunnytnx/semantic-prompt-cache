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


