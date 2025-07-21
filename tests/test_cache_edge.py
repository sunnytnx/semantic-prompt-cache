import pytest

from semantic_cache.cache import SemanticCache
from semantic_cache.models import CacheError


def test_cache_validation_errors() -> None:
    with pytest.raises(CacheError):
        SemanticCache(similarity_threshold=1.5)
    with pytest.raises(CacheError):
        SemanticCache(ttl_sec=-1.0)


