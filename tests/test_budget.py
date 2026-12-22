"""Focused tests for paper.budget (sweep, golden validation, tie isolation, exact weighted replay)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper import budget, m2, metrics
from paper.boards import Run



class _ClusteredBoard:
    """Minimal board shim allowing duplicated runs to keep their original leave-out cluster key."""

    def __init__(self, corpus: str, runs: list[Run], groups: list[str]):
        self.corpus = corpus
        self.runs = runs
        self._groups = groups

    def __len__(self) -> int:
        return len(self.runs)

    def labels(self) -> np.ndarray:
        return np.array([r.label for r in self.runs], dtype=np.int64)

    def group_strs(self) -> list[str]:
        return list(self._groups)


def _expand_for_replay(board, fold, delivered, w):
    runs, groups, exp_fold, exp_deliv = [], [], [], []
    orig_groups = board.group_strs()
    for i, mult in enumerate(w):
        r = board.runs[i]
        for copy in range(int(mult)):
            runs.append(Run(corpus=r.corpus, key=(*r.key, f"__c{copy}"), label=r.label, n_steps=r.n_steps,
                            agent_model=r.agent_model, domain=r.domain, task_id=r.task_id))
            groups.append(orig_groups[i])
            exp_fold.append(int(fold[i]))
            exp_deliv.append(delivered[i])
    return _ClusteredBoard(board.corpus, runs, groups), np.asarray(exp_fold, dtype=np.int64), exp_deliv


@pytest.fixture(scope="module")
def inputs():
    return budget.load_inputs()


def test_c2_repeats_at_each_live_look(inputs):
    board = inputs.boards["swegym"]
    delivered, ks = budget.build_delivered(board, inputs, "gpt62sol", "C2")
    assert ks == budget.KS
    for run, row in zip(board.runs, delivered):
        assert [k for k, score in row] == [k for k in ks if run.n_steps > k]
        assert len({score for k, score in row}) == 1
    fold = inputs.folds.outer_ids(board)
    alert_k, _ = m2.replay(board, fold, delivered, inputs.folds.n_folds, budget=0.20, ks=ks)
    assert any(a in ks for a in alert_k)


def test_sweep_and_golden_validation(inputs):
    sweep, raw_ref = budget.run_sweep(inputs)
    val = budget.validate_golden(raw_ref)
    assert val["ok"], val["mismatches"]
    assert val["checks"] == 42  # 2 corpora * 3 judges * (2 C2 + 2 LIVE + 3 POST)
    assert val["mismatches"] == []

    for corpus in budget.CORPORA:
        for mode in budget.MODES:
            for judge in budget.FRONTIER_JUDGES:
                for b in budget.BUDGETS:
                    cell = sweep[corpus][mode][judge][budget.budget_key(b)]
                    assert cell["n_folds"] == 5
                    assert cell["n_infeasible_folds"] == len(cell["infeasible_folds"])
                    assert cell["tp"] / cell["n_failed"] == pytest.approx(cell["tpr"])
                    assert cell["fp"] / cell["n_successful"] == pytest.approx(cell["fpr"])
                    if mode == "LIVE":
                        assert cell["lead_time"] is not None
                    else:
                        assert cell["lead_time"] is None
                    for fd in cell["fold_cutoffs"].values():
                        assert fd["calibration_successful_alerted"] <= fd["calibration_budget_cap"] + 1e-12
                        assert fd["feasible"] == (fd["cutoff"] is not None)


@pytest.mark.parametrize("corpus,mode,judge", [
    ("swegym", "C2", "gpt62sol"),
    ("swegym", "LIVE", "claudeopus55"),
    ("swegym", "POST", "gemini4neon"),
    ("taubench", "C2", "claudeopus55"),
    ("taubench", "LIVE", "gpt62sol"),
    ("taubench", "POST", "gpt62sol"),
])
def test_fast_weighted_replay_matches_m2_replay_on_expanded_draws(inputs, corpus, mode, judge):
    board = inputs.boards[corpus]
    fold = inputs.folds.outer_ids(board)
    delivered, ks = budget.build_delivered(board, inputs, judge, mode)
    caches = budget.prepare_fold_caches(board, fold, delivered, inputs.folds.n_folds, ks)

    bd = metrics.board_draws(board, n_boot=5, seed=budget.SEED)
    W = bd.run_weights(np.arange(len(board)))
    cands = ("all", "passed") if mode == "POST" else ("all",)
    test_budgets = (0.01, 0.05, 0.20)
    fast = budget.fast_replay_draws(caches, W, budgets=test_budgets, candidate_modes=cands,
                                    include_raw_post=(mode == "POST"), batch_size=3)

    for draw_i in (0, 2, 4):
        w = W[draw_i]
        eb, ef, ed = _expand_for_replay(board, fold, delivered, w)
        ey = eb.labels()
        n_f = int((ey == 1).sum())
        n_s = int((ey == 0).sum())
        for cand in cands:
            for b in test_budgets:
                ak, cuts = m2.replay(eb, ef, ed, inputs.folds.n_folds, budget=b, ks=ks, candidates=cand)
                tp = sum(1 for i, a in enumerate(ak) if a is not None and ey[i] == 1) / n_f
                fp = sum(1 for i, a in enumerate(ak) if a is not None and ey[i] == 0) / n_s
                n_inf = sum(1 for c in cuts.values() if c["cutoff"] is None)
                assert fast[(cand, b)]["tpr"][draw_i] == pytest.approx(tp, abs=1e-12)
                assert fast[(cand, b)]["fpr"][draw_i] == pytest.approx(fp, abs=1e-12)
                assert int(fast[(cand, b)]["n_infeasible"][draw_i]) == n_inf

        if mode == "POST":
            scores = np.array([d[0][1] for d in ed], dtype=np.float64)
            for b in test_budgets:
                tp_r = fp_r = tp_c = fp_c = 0.0
                for f in range(inputs.folds.n_folds):
                    fd = budget._raw_post_threshold_fold(scores, ey, np.flatnonzero(ef != f),
                                                         np.flatnonzero(ef == f), b)
                    tp_r += fd["tp_rand"]
                    fp_r += fd["fp_rand"]
                    tp_c += fd["tp_cons"]
                    fp_c += fd["fp_cons"]
                assert fast[("raw_rand", b)]["tpr"][draw_i] == pytest.approx(tp_r / n_f, abs=1e-12)
                assert fast[("raw_rand", b)]["fpr"][draw_i] == pytest.approx(fp_r / n_s, abs=1e-12)
                assert fast[("raw_cons", b)]["tpr"][draw_i] == pytest.approx(tp_c / n_f, abs=1e-12)
                assert fast[("raw_cons", b)]["fpr"][draw_i] == pytest.approx(fp_c / n_s, abs=1e-12)


def test_post_tie_isolation_invariants_and_telescope(inputs):
    pt = budget.run_post_tie_diagnostics(inputs)
    for corpus in budget.CORPORA:
        for judge in budget.FRONTIER_JUDGES:
            for b in budget.BUDGETS:
                entry = pt[corpus][judge]["by_budget"][budget.budget_key(b)]
                for fd in entry["per_fold"].values():
                    assert fd["calib_succ_rand_expected"] == pytest.approx(fd["target_successful"], abs=1e-12)
                    assert fd["calib_succ_conservative"] <= fd["target_successful"] + 1e-12
                    assert 0.0 <= fd["boundary_prob"] <= 1.0
                cons = entry["raw_threshold_conservative"]
                rand = entry["raw_threshold_randomized"]
                incl = entry["raw_threshold_inclusive"]
                assert cons["tpr"] <= rand["expected_tpr"] + 1e-12 <= incl["tpr"] + 1e-12
                assert cons["fpr"] <= rand["expected_fpr"] + 1e-12 <= incl["fpr"] + 1e-12
                md = entry["mechanism_deltas"]
                for metric in ("tpr", "fpr"):
                    lhs = (md["tie_mass_rand_minus_cons"][metric]
                           - md["m2_rank_passed_only_minus_cons"][metric]
                           - md["m2_candidates_all_minus_passed_only"][metric])
                    assert lhs == pytest.approx(md["total_rand_minus_m2_all"][metric], abs=1e-12)


def test_raw_post_threshold_synthetic_exact():
    # Calibration passes: 4 at 100, 6 at 50 (total 10). Budget 0.20 -> target 2.0 -> p = 0.5 at 100.
    # Held-out: failed at 120 (strictly above training passes), failed at 100, succ at 100, failed at 50.
    scores = np.array([100, 100, 100, 100, 50, 50, 50, 50, 50, 50, 120, 100, 100, 50], dtype=np.float64)
    y = np.array([0] * 10 + [1, 1, 0, 1], dtype=np.int64)
    calib = np.arange(10)
    held = np.arange(10, 14)
    fd = budget._raw_post_threshold_fold(scores, y, calib, held, budget=0.20)
    assert fd["threshold"] == 100.0
    assert fd["boundary_prob"] == pytest.approx(0.5)
    assert fd["tp_cons"] == 1          # only failed at 120
    assert fd["fp_cons"] == 0
    assert fd["tp_rand"] == pytest.approx(1.5)   # 1 + 0.5 * 1
    assert fd["fp_rand"] == pytest.approx(0.5)   # 0 + 0.5 * 1
    assert fd["tp_incl"] == 2
    assert fd["fp_incl"] == 1


def test_no_alert_from_missing_calibration_score():
    cuts = budget._cutoffs_from_lifetime(
        np.ones((1, 2)), np.ones((1, 2)), np.ones((1, 1)), np.array([0]),
        np.array([0, 1]), np.array([False, True]), 0.05, "all",
    )
    assert cuts.tolist() == [1.0]
