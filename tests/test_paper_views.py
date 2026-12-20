"""The GRADE-free views reproduce the request hashes the paper's judges were sent.

A small fixed sample of board runs (the first and the last run of each corpus in ``data/firstk/folds.json``, plus the
runs with the most and the fewest steps, so the long-trace window cut and the shortest traces are both exercised) is
loaded from the pinned upstream revisions and rendered; every rendered request's ``request_sha256`` must equal the one
shipped in ``paper/data/request_hashes.json.gz`` (one hash per corpus, view, k, and run key; the fixture keeps the
tau-bench hashes and takes the SWE-Gym hashes from the six redrawn-board request manifests, through
``tools/export_request_hashes.py``; no request text is shipped). The test skips, naming the reason, when the pinned corpora or the pinned tokenizers are unavailable;
the pure-Python checks below it run everywhere.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper.views import FOLDS_PATH, KS, POST  # noqa: E402
from paper.views import _grade_vendor as gv  # noqa: E402
from paper.views.build import canonical_json, request_sha256  # noqa: E402

HASHES = ROOT / "paper" / "data" / "request_hashes.json.gz"


def test_pins_match_the_golden_board():
    """The revisions this package fetches are the ones tests/golden/board.txt records."""
    line = next(ln for ln in (ROOT / "tests" / "golden" / "board.txt").read_text(encoding="utf-8").splitlines()
                if ln.startswith("Corpus revisions"))
    assert f"SWE-Gym={gv.SWEGYM_REVISION}" in line
    assert f"tau-bench={gv.TAU_REVISION}" in line


def test_request_sha256_is_sha256_of_canonical_json():
    messages = [{"role": "system", "content": "é\n"}, {"role": "user", "content": "x"}]
    assert canonical_json(messages) == '[{"content":"é\\n","role":"system"},{"content":"x","role":"user"}]'
    import hashlib
    assert request_sha256(messages) == hashlib.sha256(canonical_json(messages).encode("utf-8")).hexdigest()


def test_output_format_matches_the_judge_files(tmp_path):
    """score_auditor writes the layout of paper/data/judges/*.json.gz: compact JSON rows, sorted, gzip."""
    from paper import score_auditor as sa

    ref = ROOT / "paper" / "data" / "judges" / "gpt62sol.json.gz"
    rows = json.loads(gzip.open(ref).read())
    assert sorted(rows[::-1], key=sa._sort_key) == rows   # the reference file is in the writer's order
    out = tmp_path / "gpt62sol.json.gz"
    sa.write_rows(out, rows)
    assert gzip.open(out).read() == gzip.open(ref).read()


def _sample_keys(boards) -> dict[str, set[str]]:
    sample = {}
    for corpus, board in boards.items():
        runs = board.runs
        longest = max(runs, key=lambda r: r.n_steps)
        shortest = min(runs, key=lambda r: r.n_steps)
        sample[corpus] = {runs[0].key_str, runs[-1].key_str, longest.key_str, shortest.key_str}
    return sample


def _stored_hashes() -> dict:
    stored = {}
    for corpus, view, k, run_key, sha in json.loads(gzip.open(HASHES).read()):
        stored.setdefault((corpus, view, k, run_key), set()).add(sha)
    return stored


def test_shipped_hashes_cover_every_request():
    stored = _stored_hashes()
    assert len(stored) == 13133 and all(len(v) == 1 for v in stored.values())


def test_rendered_requests_reproduce_the_stored_request_hashes():
    stored = _stored_hashes()
    try:
        from paper.views.boards import load_boards
        boards = load_boards()
    except (ImportError, OSError) as exc:  # the pinned corpora are neither cached nor fetchable
        pytest.skip(f"pinned corpora unavailable: {type(exc).__name__}: {exc}")
    try:
        from paper.views.build import iter_requests, make_renderer
        renderer = make_renderer()
    except (ImportError, OSError) as exc:  # the pinned tokenizers are neither cached nor fetchable
        pytest.skip(f"pinned tokenizers unavailable: {type(exc).__name__}: {exc}")

    sample = _sample_keys(boards)
    keys = set().union(*sample.values())
    seen, bad, views = 0, [], set()
    for req in iter_requests(boards, renderer, run_keys=keys):
        seen += 1
        views.add((req.corpus, req.view))
        want = stored.get(req.ident)
        if want is None:
            # C1 and the frontier views are stored for the whole board, so a rendered request without a hash is a bug
            bad.append((req.ident, "no stored hash"))
        elif want != {req.sha256}:
            bad.append((req.ident, "hash differs"))
    assert not bad, f"{len(bad)} of {seen} requests differ, first: {bad[:3]}"
    # 2 corpora x (full, C1, C2, C3) rendered, and the grid reaches k = 32 and post on the sampled runs
    assert views == {(c, v) for c in ("swegym", "taubench") for v in ("full", "C1", "C2", "C3")}
    assert seen >= 2 * (1 + len(KS) + 1) and POST == "post"


def test_step_counts_equal_the_table():
    """Every sampled run's vendored step count equals folds.json n_steps (load_boards also asserts it for all runs)."""
    try:
        from paper.views.boards import load_boards
        boards = load_boards()
    except (ImportError, OSError) as exc:
        pytest.skip(f"pinned corpora unavailable: {type(exc).__name__}: {exc}")
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))["corpora"]
    for corpus, name in (("swegym", "swegym"), ("taubench", "tau")):
        table = dict(zip(folds[name]["keys"], folds[name]["n_steps"]))
        assert [r.key_str for r in boards[corpus]] == folds[name]["keys"]
        assert all(table[r.key_str] == r.n_steps for r in boards[corpus])
