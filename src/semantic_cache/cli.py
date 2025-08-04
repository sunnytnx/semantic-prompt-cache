"""CLI simulation runner for demonstrating exact & semantic cache hits."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .cache import SemanticCache


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="semantic-prompt-cache")
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args(list(argv) if argv is not None else None)

    cache = SemanticCache(similarity_threshold=args.threshold)
    cache.put("Explain Reciprocal Rank Fusion in RAG", "RRF combines ranked lists via 1/(k+r).")
    exact = cache.get("Explain   Reciprocal Rank Fusion in RAG")
    semantic = cache.get("Explain Reciprocal Rank Fusion for RAG")
    miss = cache.get("Bake banana bread")
    st = cache.stats()
    print(
        json.dumps(
            {
                "exact_tier": exact.tier,
                "semantic_tier": semantic.tier,
                "miss_tier": miss.tier,
                "hit_rate": st.hit_rate,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
