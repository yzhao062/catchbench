"""``paper/fit`` refits the structural readers and redraws the outside training pools the paper used.

The two fast stages run here. ``pools`` must write the three pool files whose canonical JSON, without the recorded
Python and numpy versions and the local snapshot path, has the SHA-256 in ``paper/fit/golden.json``.
``structural`` must reproduce every field of ``paper/data/strict_structural.json`` except the out-of-fold scores
and the within-fold, within-agent-model, and contrast summaries computed from them. The agent-model reader's scores
must equal the shipped ones. The size curve's out-of-fold scores must lie within 1.1e-4 of them and the size curve +
dependencies' within 1e-5: between scipy builds (conda-forge's links OpenBLAS, the PyPI wheel Apple's Accelerate)
they moved by up to 1.01e-4 and 7.3e-6. ``python -m paper.fit.check`` compares
byte for byte in the environment of ``paper/fit/README.md``. The text, R2, request-classifier, and embedding stages
take minutes and run through ``python -m paper.fit.run``. The test skips, naming the reason, when the pinned corpora
or the ``fit`` extra are unavailable.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCORE_TOLERANCE = {"R0": 1.1e-4, "R-dep": 1e-5, "R1": 0.0}


def _without_scores(structural: dict) -> dict:
    """The structural file without the fields that depend on the scipy build."""
    out = json.loads(json.dumps(structural))
    for entry in out["corpora"].values():
        for values in entry["points"].values():
            del values["within_fold"], values["contrasts"], values["oof"]["scores"]
            values.pop("within_agent_model", None)  # tau-bench only
    return out


def test_structural_and_pool_stages_reproduce_the_paper_files(tmp_path):
    missing = [m for m in ("torch", "pyarrow", "huggingface_hub") if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"the fit extra is not installed: {', '.join(missing)}")
    from paper.fit._grade import grade
    from paper.fit.pools import _tau_snapshot_dir
    from paper.views.boards import load_boards

    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        try:
            load_boards()
        except OSError as exc:  # the pinned corpora are not cached
            pytest.skip(f"pinned corpora unavailable offline: {type(exc).__name__}: {exc}")
        try:
            g = grade()
        except ImportError as exc:  # no GRADE checkout on GRADE_DIR
            pytest.skip(f"GRADE is not reachable: {exc}")
        outside = _tau_snapshot_dir(g)
    finally:
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous
    if len(list(outside.glob("*.jsonl"))) < 30:  # the four board files and the 26 outside ones
        pytest.skip(f"the outside tau-bench files are not cached in {outside}; HF_HUB_OFFLINE=0 python -m "
                    "paper.fit.pools --out-dir \"$TMPDIR/catchbench-pools\" fetches them")

    from paper.fit.check import stripped_sha256

    env = {**os.environ, "HF_HUB_OFFLINE": "1",
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    for stage in ("structural", "pools"):
        done = subprocess.run([sys.executable, "-m", f"paper.fit.{stage}", "--out-dir", str(tmp_path / stage)],
                              cwd=ROOT, env=env, capture_output=True, text=True)
        assert done.returncode == 0, f"{stage}: {done.stderr[-2000:]}"
    got = json.loads((tmp_path / "structural" / "strict_structural.json").read_text(encoding="utf-8"))
    want = json.loads((ROOT / "paper" / "data" / "strict_structural.json").read_text(encoding="utf-8"))
    assert _without_scores(got) == _without_scores(want)
    for corpus, entry in want["corpora"].items():
        for point, values in entry["points"].items():
            oof, ref = got["corpora"][corpus]["points"][point]["oof"], values["oof"]
            assert oof["scores"].keys() == ref["scores"].keys(), (corpus, point)
            for reader, scores in ref["scores"].items():
                gap = max(abs(a - b) for a, b in zip(oof["scores"][reader], scores, strict=True))
                assert gap <= SCORE_TOLERANCE[reader], (corpus, point, reader, gap)
    golden = json.loads((ROOT / "paper" / "fit" / "golden.json").read_text(encoding="utf-8"))["stripped_sha256"]
    for rel, want in golden.items():
        if rel.startswith("pools/"):
            assert stripped_sha256(tmp_path / rel) == want, rel
