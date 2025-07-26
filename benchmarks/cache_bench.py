"""Simulate cache hit rates over noisy paraphrased query traffic."""

from semantic_cache import SemanticCache


def main() -> None:
    cache = SemanticCache(max_entries=64, similarity_threshold=0.72)
    cache.put("How does hybrid RAG combine BM25 and vector search?", "Uses RRF.")
    cache.put("What is prompt injection detection?", "Scans untrusted inputs.")
    queries = [
        "How does hybrid RAG combine BM25 and vector search?",
        "How does hybrid RAG combine BM25 and dense vector search?",
        "What is prompt injection detection?",
        "Completely novel query about astronomy",
    ]
    for q in queries:
        cache.get(q)
    print("HitRate:", cache.stats().hit_rate)


if __name__ == "__main__":
    main()
