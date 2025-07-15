"""Namespace-prefixed helper for multi-tenant cache isolation."""

from __future__ import annotations

from .cache import SemanticCache
from .models import CacheLookup


class TenantCacheView:
    """Bind a SemanticCache to a fixed tenant/model namespace."""

    def __init__(self, cache: SemanticCache, namespace: str) -> None:
        self.cache = cache
        self.namespace = namespace

    def put(self, prompt: str, response: str) -> str:
        return self.cache.put(prompt, response, namespace=self.namespace)

    def get(self, prompt: str) -> CacheLookup:
        return self.cache.get(prompt, namespace=self.namespace)
