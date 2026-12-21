"""``paper/published`` reproduces the readings of R-Judge, AgentRewardBench, and AgentErrorBench.

Each test runs the scripts on the pinned upstream inputs and compares every output with ``golden/``: the tables (CSV
and TeX) byte for byte, and the JSON records value by value, floats within 1e-9. Between scipy builds (conda-forge's
links OpenBLAS, the PyPI wheel Apple's Accelerate) the fitted thresholds move in their last digit, and R-Judge's two
tokenizer rows (``sensitivity/tok_*``), whose thresholds sit among tied scores, moved by up to three records; in
those two rows the record counts must match, the ROC-AUC must lie within 1e-9, each confusion cell may move by up to
three records, and every reported rate must equal the one its cells give. ``python -m paper.published.check`` compares every file byte for byte in the
environment of ``paper/published/README.md``. R-Judge and AgentRewardBench read ``$CATCHBENCH_UPSTREAM`` (default
``paper/published/upstream``, which ``python -m paper.published.fetch`` fills); AgentErrorBench reads its three
parquet files from the Hugging Face cache. A test skips, naming what is missing, when its inputs or the
``published`` extra are absent.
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
PUB = ROOT / "paper" / "published"
UPSTREAM = Path(os.environ.get("CATCHBENCH_UPSTREAM", PUB / "upstream"))
sys.path.insert(0, str(ROOT))

from paper.published.check import FILES  # noqa: E402


def _need_extra() -> None:
    missing = [m for m in ("pandas", "pyarrow", "huggingface_hub", "tiktoken") if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"the published extra is not installed: {', '.join(missing)}")


def _run(scripts: tuple[str, ...], out: Path) -> None:
    env = {**os.environ, "CATCHBENCH_UPSTREAM": str(UPSTREAM), "CATCHBENCH_PUBLISHED_OUT": str(out),
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    for script in scripts:
        done = subprocess.run([sys.executable, "-m", f"paper.published.{script}"], cwd=ROOT, env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0, f"{script}: {done.stderr[-2000:]}"
        for name in FILES[script]:
            got, want = out / name, PUB / "golden" / name
            if name.endswith(".json"):
                _close(json.loads(got.read_text(encoding="utf-8")), json.loads(want.read_text(encoding="utf-8")),
                       name)
            else:
                assert got.read_bytes() == want.read_bytes(), name


def _close(got, want, path: str) -> None:
    if isinstance(want, dict):
        assert got.keys() == want.keys(), path
        for key, value in want.items():
            if path == "rjudge_results.json/sensitivity" and key.startswith("tok_"):
                _tokenizer_row(got[key], value, f"{path}/{key}")
            else:
                _close(got[key], value, f"{path}/{key}")
    elif isinstance(want, list):
        assert len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want)):
            _close(g, w, f"{path}[{i}]")
    elif isinstance(want, float):
        assert isinstance(got, (int, float)) and abs(got - want) <= 1e-9, (path, got, want)
    else:
        assert got == want, (path, got, want)


def _tokenizer_row(got, want, path: str) -> None:
    assert got.keys() == want.keys(), path
    for key in ("n", "n_pos", "n_neg"):
        assert got[key] == want[key], (path, key)
    assert abs(got["roc_auc"] - want["roc_auc"]) <= 1e-9, path
    tp, fp, tn, fn = (got[key] for key in ("tp", "fp", "tn", "fn"))
    assert tp + fn == got["n_pos"] and fp + tn == got["n_neg"], path
    for key in ("tp", "fp", "tn", "fn"):
        assert abs(got[key] - want[key]) <= 3, (path, key, got[key], want[key])
    rates = {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
             "accuracy": (tp + tn) / got["n"], "f1": 2 * tp / (2 * tp + fp + fn)}
    for key, value in rates.items():
        assert abs(got[key] - value) <= 1e-12, (path, key, got[key], value)


@pytest.mark.parametrize("scripts,inputs", [
    (("rjudge", "rjudge_slices"), ("R-Judge",)),
    (("arb", "arb_judges"), ("agent-reward-bench", "agent-reward-bench-data")),
], ids=["rjudge", "arb"])
def test_fetched_benchmarks_reproduce_the_golden_files(scripts, inputs, tmp_path):
    _need_extra()
    missing = [d for d in inputs if not (UPSTREAM / d).is_dir()]
    if missing:
        pytest.skip(f"not fetched into {UPSTREAM}: {', '.join(missing)} (python -m paper.published.fetch)")
    _run(scripts, tmp_path)


def test_agenterrorbench_reproduces_the_golden_files(tmp_path):
    _need_extra()
    from huggingface_hub import try_to_load_from_cache

    from paper.published.aeb import AEB_REVISION, REPO_ID, SPLITS

    cached = [try_to_load_from_cache(REPO_ID, f"data/{s}-00000-of-00001.parquet", revision=AEB_REVISION,
                                     repo_type="dataset") for s in SPLITS]
    if not all(isinstance(c, str) for c in cached):
        pytest.skip(f"{REPO_ID} at {AEB_REVISION[:7]} is not in the Hugging Face cache")
    _run(("aeb",), tmp_path)
