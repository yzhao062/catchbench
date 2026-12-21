"""``paper/recognition`` reproduces the recognition counts and the paired differences of Table 29 from the cached
Who&When replies in ``data/llm_judge``, with no model call."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "paper" / "recognition" / "golden"


def test_recognition_reproduces_table_ca(tmp_path):
    env = {**os.environ, "CATCHBENCH_RECOGNITION_OUT": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    for module in ("ca_table", "differences"):
        done = subprocess.run([sys.executable, "-m", f"paper.recognition.{module}"], cwd=ROOT, env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
    for name in ("ca_table.csv", "recognition_differences.json"):
        assert (tmp_path / name).read_bytes() == (GOLDEN / name).read_bytes(), name
