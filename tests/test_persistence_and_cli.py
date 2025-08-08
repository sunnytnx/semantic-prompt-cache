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


def test_cli_and_quickstart(capsys) -> None:
    assert main(["--threshold", "0.75"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exact_tier"] == "exact"
    assert payload["miss_tier"] == "miss"

    proc = subprocess.run([sys.executable, "examples/quickstart.py"], text=True, capture_output=True)
    assert proc.returncode == 0
