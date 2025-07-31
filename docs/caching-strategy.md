# Two-Tier Semantic Cache Strategy

Tier 1 checks normalized SHA-256 hashes in O(1); Tier 2 checks cosine similarity across stored prompt embeddings.
Expired entries are evicted lazily before reads, writes, and stats rollups.
