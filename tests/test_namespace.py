from semantic_cache.cache import SemanticCache
from semantic_cache.namespace import TenantCacheView


def test_tenant_cache_view_exact_lookup() -> None:
    base = SemanticCache(similarity_threshold=0.99)
    t1 = TenantCacheView(base, "tenant-a")
    t1.put("status", "ok-a")
    assert t1.get("status").response == "ok-a"
    assert base.get("status", namespace="tenant-b").tier != "exact"
