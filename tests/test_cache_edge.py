import pytest

from semantic_cache.cache import SemanticCache
from semantic_cache.models import CacheError


def test_cache_validation_errors() -> None:
    with pytest.raises(CacheError):
        SemanticCache(similarity_threshold=1.5)
    with pytest.raises(CacheError):
        SemanticCache(ttl_sec=-1.0)


def test_cache_stats_empty_hit_rate() -> None:
    cache = SemanticCache()
    assert cache.stats().hit_rate == 0.0
