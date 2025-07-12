from semantic_cache.cache import SemanticCache
from semantic_cache.middleware import CachedLLMWrapper


def test_cached_llm_wrapper_avoids_duplicate_calls() -> None:
    cache = SemanticCache(similarity_threshold=0.72)
    wrapped = CachedLLMWrapper(lambda p: f"ans:{p}", cache=cache)
    assert wrapped("Explain RRF rank fusion") == "ans:Explain RRF rank fusion"
    assert wrapped("Explain RRF rank fusion") == "ans:Explain RRF rank fusion"
    assert wrapped.upstream_calls == 1


