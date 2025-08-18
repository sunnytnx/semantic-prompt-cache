# semantic-prompt-cache

Two-tier LLM response cache combining O(1) SHA-256 exact lookup with cosine semantic similarity fallback, LRU capacity eviction, TTL expiration, and cache hit-rate metrics.

## Features

- **Tier 1 (Exact Match)**: Normalized SHA-256 prompt keying with instant hit resolution.
- **Tier 2 (Semantic Match)**: Hashed n-gram embedding cosine lookup above `similarity_threshold`.
- **Eviction & Expiry**: Strict LRU ordering (`OrderedDict`) plus injectable clock TTL invalidation.
- **Hit-Rate Metrics**: Tracks exact hits, semantic hits, misses, and evictions.
## Usage

```bash
python3 examples/quickstart.py
pytest -v
```
