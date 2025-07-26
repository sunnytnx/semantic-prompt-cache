import subprocess
import sys


def test_cache_benchmark_runs() -> None:
    proc = subprocess.run([sys.executable, "benchmarks/cache_bench.py"], text=True, capture_output=True)
    assert proc.returncode == 0
    assert "HitRate:" in proc.stdout
