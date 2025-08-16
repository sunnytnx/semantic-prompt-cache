from semantic_cache.cache import SemanticCache
from semantic_cache.middleware import CachedLLMWrapper


def test_cached_llm_wrapper_avoids_duplicate_calls() -> None:
    cache = SemanticCache(similarity_threshold=0.72)
    wrapped = CachedLLMWrapper(lambda p: f"ans:{p}", cache=cache)
    assert wrapped("Explain RRF rank fusion") == "ans:Explain RRF rank fusion"
    assert wrapped("Explain RRF rank fusion") == "ans:Explain RRF rank fusion"
    assert wrapped.upstream_calls == 1


def test_cached_wrapper_miss_increments_calls() -> None:
    wrapped = CachedLLMWrapper(lambda p: p.upper(), cache=SemanticCache(similarity_threshold=0.99))
    assert wrapped('one') == 'ONE'
    assert wrapped('two different query') == 'TWO DIFFERENT QUERY'
    assert wrapped.upstream_calls == 2
