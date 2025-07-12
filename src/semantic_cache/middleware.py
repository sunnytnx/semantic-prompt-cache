"""Cached LLM call wrapper tracking cost and call avoidance."""

from __future__ import annotations

from collections.abc import Callable

from .cache import SemanticCache


class CachedLLMWrapper:
    """Wrap any text -> text LLM callable with SemanticCache."""

    def __init__(self, generate_fn: Callable[[str], str], cache: SemanticCache | None = None) -> None:
        self.generate_fn = generate_fn
        self.cache = cache or SemanticCache()
        self.upstream_calls = 0

    def __call__(self, prompt: str, namespace: str = "default") -> str:
        lookup = self.cache.get(prompt, namespace=namespace)
        if lookup.hit and lookup.response is not None:
            return lookup.response
        self.upstream_calls += 1
        response = self.generate_fn(prompt)
        self.cache.put(prompt, response, namespace=namespace)
        return response
