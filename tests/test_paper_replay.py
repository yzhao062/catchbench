"""The standalone replay of the paper's fixed-prefix results (``paper/``).

``python -m paper.replay --check`` regenerates r3_six_judges.json, m2_six_judges.json, m3_readers.json,
extra_numbers_d.json, a1b_results.json, extra_numbers_a.json, f1_results.json, and alert_reference.json from the
saved answers and
score tables in ``paper/data/`` and compares them byte for byte with ``paper/golden/``. It takes about
a minute, so the test is not marked slow.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
GOLDEN_FILES = ("r3_six_judges.json", "m2_six_judges.json", "m3_readers.json", "extra_numbers_d.json",
                "a1b_results.json", "extra_numbers_a.json", "f1_results.json", "alert_reference.json")


def test_replay_check_is_byte_identical():
    done = subprocess.run([sys.executable, "-m", "paper.replay", "--check"], cwd=ROOT, capture_output=True,
                          text=True, timeout=1800)
    assert done.returncode == 0, done.stdout + done.stderr
    for name in GOLDEN_FILES:
        assert f"OK       {name}" in done.stdout


def test_golden_files_present():
    for name in GOLDEN_FILES:
        assert (PAPER / "golden" / name).is_file()


def test_shim_matches_run_table_and_folds():
    sys.path.insert(0, str(ROOT))
    from paper import boards

    loaded = boards.load_boards()          # runs boards.verify: keys, labels, n_steps, folds, counts, digest
    assert {c: len(b) for c, b in loaded.items()} == {"swegym": 376, "taubench": 660}
    folds = boards.load_folds()
    assert folds.n_folds == 5
    for corpus, b in loaded.items():
        assert sorted(set(folds.outer_ids(b).tolist())) == [0, 1, 2, 3, 4]


def test_shim_detects_a_fold_that_disagrees(monkeypatch):
    sys.path.insert(0, str(ROOT))
    from paper import boards

    loaded = boards.load_boards()
    folds = boards.load_folds()
    key = loaded["swegym"].runs[0].key_str
    folds.data["corpora"]["swegym"]["outer"][key] = (folds.data["corpora"]["swegym"]["outer"][key] + 1) % 5
    with pytest.raises(boards.BoardError, match="outer folds"):
        boards.verify(loaded, folds)


def test_first_difference_names_the_key_path():
    sys.path.insert(0, str(ROOT))
    from paper import replay

    want = json.dumps({"a": {"b": [1.0, 2.0]}}, indent=1)
    got = json.dumps({"a": {"b": [1.0, 2.5]}}, indent=1)
    assert replay.first_difference(got, want) == "a.b[1]: regenerated 2.5 vs golden 2.0"


def test_paper_package_is_self_contained():
    """No workstation path anywhere under paper/; and the replay (paper/*.py, its data and golden files, but not
    paper/views/, which vendors GRADE's loaders to render views, nor the reader fits and checks in paper/fit/,
    paper/published/, paper/pre_checks/, and paper/recognition/, which reach GRADE as the board tools do) names
    no GRADE checkout, catchbench._reuse, or cbi._grade."""
    anywhere = re.compile(r"/Users/|C:[\\/]Users|/home/[A-Za-z]", re.IGNORECASE)
    replay_only = re.compile(r"grade|_reuse", re.IGNORECASE)
    hits = []
    for path in sorted(PAPER.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json", ".md", ".txt", ".jsonl"}:
            in_views = path.relative_to(PAPER).parts[0] in {"views", "examples", "score_auditor.py", "fit",
                                                            "published", "pre_checks", "recognition"}
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if anywhere.search(line) or (not in_views and replay_only.search(line)):
                    hits.append(f"{path.relative_to(ROOT)}:{i}")
    assert not hits, hits
    for path in PAPER.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+(catchbench|cbi)\b", text, re.M), path


def test_evaluate_reproduces_a_published_judge():
    """paper.evaluate on a copy of GPT's saved scores gives GPT's published within-fold AUC and first alert."""
    sys.path.insert(0, str(ROOT))
    from paper import evaluate, run_r3

    res = json.loads(json.dumps(evaluate.evaluate(run_r3.JUDGES["gpt62sol"], name="copy", reference=())))
    r3 = json.loads((PAPER / "golden" / "r3_six_judges.json").read_text(encoding="utf-8"))
    m2 = json.loads((PAPER / "golden" / "m2_six_judges.json").read_text(encoding="utf-8"))
    for corpus in ("swegym", "taubench"):
        assert res["first_alert"][corpus]["copy"] == m2[corpus]["gpt62sol"]
        for point, entry in r3[corpus]["points"].items():
            got = res["auc"][corpus]["points"][point]["auc"]["copy"]
            want = entry["auc"]["gpt62sol"]      # the golden file rounds AUC and interval ends to four places
            assert {k: round(v, 4) if isinstance(v, float) else v for k, v in got.items()} == want


def test_readme_first_alert_lines_match_the_replay():
    """docs/paper-replay.md's output block shows the frontier judges' golden first-alert counts."""
    sys.path.insert(0, str(ROOT))
    from paper import evaluate

    readme = (ROOT / "docs" / "paper-replay.md").read_text(encoding="utf-8")
    m2 = json.loads((PAPER / "golden" / "m2_six_judges.json").read_text(encoding="utf-8"))
    res = {"first_alert": {c: {j: m2[c][j] for j in evaluate.REFERENCE} for c in ("swegym", "taubench")}}
    want = evaluate.report_first_alerts(res, list(evaluate.REFERENCE))
    shown = [line for line in readme.splitlines() if line.startswith(evaluate.REFERENCE)]
    assert shown == [line for line in want.splitlines() if line.startswith(evaluate.REFERENCE)]
    assert len(shown) == 6


def test_readme_auc_block_matches_the_evaluator():
    """docs/paper-replay.md's frontier-judge ROC-AUC block is what ``python -m paper.evaluate`` prints with no file."""
    sys.path.insert(0, str(ROOT))
    from paper import evaluate

    readme = (ROOT / "docs" / "paper-replay.md").read_text(encoding="utf-8")
    want = evaluate.report_auc(evaluate.reference(), list(evaluate.REFERENCE))
    assert want in readme


def test_evaluate_rejects_a_taken_name_and_unscored_rows(tmp_path):
    """A new auditor cannot take a judge's or reader's name, and rows without a score stop the evaluation."""
    import gzip
    sys.path.insert(0, str(ROOT))
    from paper import evaluate, run_r3

    rows = json.loads(gzip.open(run_r3.JUDGES["gpt62sol"]).read())
    for taken in ("gpt62sol", "R0", "R5", "R-repo"):
        with pytest.raises(ValueError, match="already a judge or reader"):
            evaluate.evaluate(run_r3.JUDGES["gpt62sol"], name=taken)
    rows[0][4], rows[0][5] = None, "invalid_score"
    bad = tmp_path / "bad.json.gz"
    bad.write_bytes(gzip.compress(json.dumps(rows).encode()))
    with pytest.raises(ValueError, match="no score"):
        evaluate.evaluate(bad, name="bad")


def test_refetch_subset_run_leaves_the_shipped_results_alone(tmp_path):
    """A run over a subset of PRE sources writes no results file unless asked; the synthetic source is offline."""
    shipped = ROOT / "tools" / "refetch_verify_results.json"
    before = shipped.read_bytes()
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "pre_refetch_verify.py"), "--sources", "synthetic"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=600,
                          env={**__import__("os").environ, "TMPDIR": str(tmp_path)})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Subset run: no results file written" in done.stdout
    assert shipped.read_bytes() == before
    assert not any(p.name.startswith("catchbench_pre_refetch_") for p in tmp_path.iterdir())


def test_refetch_on_another_data_dir_leaves_the_shipped_results_alone(tmp_path):
    """A default run on a directory other than data/pre writes no results file unless --output names one."""
    shipped = ROOT / "tools" / "refetch_verify_results.json"
    before = shipped.read_bytes()
    data_dir = tmp_path / "pre"
    (data_dir / "llm_judge_method_votes").mkdir(parents=True)
    shutil.copy(ROOT / "data" / "pre" / "synthetic.json", data_dir / "synthetic.json")
    shutil.copy(ROOT / "data" / "pre" / "llm_judge_method_votes" / "llama-3.3-70b.json",
                data_dir / "llm_judge_method_votes" / "llama-3.3-70b.json")
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "pre_refetch_verify.py"), "--data-dir", str(data_dir)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=600,
                          env={**__import__("os").environ, "TMPDIR": str(tmp_path)})
    assert done.returncode == 0, done.stdout + done.stderr
    assert shipped.read_bytes() == before


def test_the_judge_exporter_refuses_a_truncated_answer(tmp_path):
    """A judge answer cut off mid-line stops the export with its file and line, instead of leaving the
    run out of the exported cache."""
    sys.path.insert(0, str(ROOT / "tools"))
    import export_paper_scores as eps

    row = {"corpus": "swegym", "view": "full", "k": 4, "run_key": "a", "parsed": 0.5, "parse_status": "ok"}
    src = tmp_path / "answers.jsonl"
    src.write_text(json.dumps(row) + "\n" + json.dumps({**row, "run_key": "b"})[:40] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"answers\.jsonl:2: invalid judge answer JSON"):
        eps.export_judge(src)
    src.write_text(json.dumps(row) + "\n" + json.dumps({k: v for k, v in row.items() if k != "corpus"}) + "\n",
                   encoding="utf-8")
    with pytest.raises(ValueError, match=r"answers\.jsonl:2: judge answer without corpus"):
        eps.export_judge(src)
    src.write_text(json.dumps(row) + "\n" + json.dumps({**row, "view": None}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"answers\.jsonl:2: judge answer without view"):
        eps.export_judge(src)
    other = {**row, "corpus": "whoandwhen", "view": "cb-target-full"}
    src.write_text(json.dumps(row) + "\n\n" + json.dumps(other) + "\n", encoding="utf-8")
    assert eps.export_judge(src) == [["swegym", "full", 4, "a", 0.5, "ok"]]
