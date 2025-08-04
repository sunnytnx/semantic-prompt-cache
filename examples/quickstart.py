"""Quickstart showing exact, semantic, and TTL-expiring cache behavior."""

from semantic_cache import SemanticCache


def main() -> None:
    cache = SemanticCache(max_entries=10, similarity_threshold=0.75)
    cache.put("How does BM25 scoring work?", "BM25 uses term frequency saturation and IDF.")
    print("Exact:", cache.get("How does BM25 scoring work?"))
    print("Semantic:", cache.get("How does BM25 score work?"))
    print("Miss:", cache.get("Explain quantum entanglement"))
    print("Stats:", cache.stats())


if __name__ == "__main__":
    main()
