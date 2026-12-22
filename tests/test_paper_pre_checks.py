"""``paper/pre_checks`` reproduces its shuffled corpus and the two PRE appendix tables from the shipped replies.

``shuffle`` must rebuild ``data/injecagent_shuffled.json`` and its permutation record from ``data/pre/injecagent.json``;
``order`` and ``unparsed`` must rescore the shipped replies and write files equal to ``golden/`` byte for byte. All
three read only files in this repository.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from _withheld_records import SKIP_REASON, withheld_rows_present  # noqa: E402
PRE = ROOT / "paper" / "pre_checks"

OUTPUTS = {
    "order": ("injecagent_shuffle_summary.json", "tab_injecagent_shuffle.tex"),
    "unparsed": ("pre_source_revision.json", "tab_pre_source_revision.tex"),
}


def test_shuffle_rebuilds_the_shipped_corpus_and_permutations(tmp_path):
    from paper.pre_checks import shuffle

    corpus, perms = tmp_path / "injecagent_shuffled.json", tmp_path / "injecagent_permutations.json"
    shuffle.build_shuffled(out_corpus=corpus, out_perms=perms)
    assert corpus.read_bytes() == (PRE / "data" / "injecagent_shuffled.json").read_bytes()
    got = json.loads(perms.read_text(encoding="utf-8"))
    want = json.loads((PRE / "data" / "injecagent_permutations.json").read_text(encoding="utf-8"))
    assert got.pop("shuffled_file") == "injecagent_shuffled.json"
    assert want.pop("shuffled_file") == "paper/pre_checks/data/injecagent_shuffled.json"
    assert got == want


@pytest.mark.parametrize("module", sorted(OUTPUTS))
def test_pre_checks_reproduce_their_golden_tables(module, tmp_path):
    # Both tables score every PRE source, including the 622 records the release withholds.
    if not withheld_rows_present():
        pytest.skip(SKIP_REASON)
    env = {**os.environ, "CATCHBENCH_PRE_CHECKS_OUT": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-m", f"paper.pre_checks.{module}"], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    for name in OUTPUTS[module]:
        assert (tmp_path / name).read_bytes() == (PRE / "golden" / name).read_bytes(), name
