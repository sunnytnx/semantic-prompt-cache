import json
import subprocess
import sys
from pathlib import Path

from semantic_cache.cache import SemanticCache
from semantic_cache.cli import main


def test_save_and_load_json(tmp_path: Path) -> None:
    cache = SemanticCache()
    cache.put("alpha query", "alpha answer")
    out = tmp_path / "cache.json"
    cache.save_json(out)

    restored = SemanticCache()
    assert restored.load_json(out) == 1
    assert restored.get("alpha query").response == "alpha answer"


