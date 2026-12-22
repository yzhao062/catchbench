"""Focused unit and integration tests for paper.paired."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper import metrics, paired
from paper.a1b import FRONT
from paper.boards import KS, TAUBENCH, Board, Run, load_boards, load_folds


def _synthetic_board(task_labels: dict[str, tuple[int, int, int, int]]) -> tuple[Board, np.ndarray]:
    """Build a 4-agent synthetic tau-bench board with uniform outer fold per task."""
    agents = ("a", "b", "c", "d")
    runs: list[Run] = []
    folds: list[int] = []
    for ti, (task_id, labs) in enumerate(sorted(task_labels.items())):
        dom = "airline" if ti % 2 == 0 else "retail"
        for a, lab in zip(agents, labs):
            runs.append(
                Run(
                    corpus=TAUBENCH,
                    key=(a, dom, task_id),
                    label=lab,
                    n_steps=10,
                    agent_model=a,
                    domain=dom,
                    task_id=task_id,
                )
            )
            folds.append(ti % 2)
    return Board(TAUBENCH, runs), np.asarray(folds, dtype=np.int64)


def test_agent_only_score_gives_exact_half_on_balanced_12():
    # Every agent pair appears in both directions, heavily imbalanced toward 'd' failing.
    board, fold = _synthetic_board({
        "t1": (0, 0, 0, 1),
        "t2": (0, 0, 0, 1),
        "t3": (0, 0, 0, 1),
        "t4": (1, 0, 0, 0),
        "t5": (0, 1, 0, 0),
        "t6": (0, 0, 1, 0),
        "t7": (1, 1, 1, 0),
    })
    tp = paired.build_within_task_pairs(board, folds=fold)
    assert tp.n_mixed_tasks == 7
    assert (tp.cell_counts > 0).all()

    rank = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    scores = np.array([rank[r.agent_model] for r in board.runs], dtype=np.float64)
    cred = paired.pair_credits(scores, tp)
    stats = paired._point_stats_from_credits(cred, tp)

    # Pure agent identity is strongly > 0.5 on unbalanced pair_equal, but exactly 0.5 balanced_12.
    assert stats["pair_equal"] > 0.55
    assert stats["balanced_12"] == pytest.approx(0.5)
    assert np.allclose(stats["model_pairs"], 0.5)

    draws = metrics.board_draws(board, n_boot=200, seed=7)
    bt = paired.bootstrap_within_task(draws, tp, {"agent_only": scores})
    valid = ~np.isnan(bt["balanced_12"]["agent_only"])
    assert valid.any()
    assert bt["n_undef_bal12"] == int((~valid).sum())
    assert np.allclose(bt["balanced_12"]["agent_only"][valid], 0.5)


def test_bootstrap_matches_bruteforce_expand_draw_and_tracks_undefined():
    board, fold = _synthetic_board({
        "t1": (1, 0, 0, 0),
        "t2": (0, 1, 0, 0),
        "t3": (0, 0, 1, 0),
        "t4": (0, 0, 0, 1),
        "t5": (0, 1, 1, 1),
        "t6": (1, 0, 1, 1),
    })
    tp = paired.build_within_task_pairs(board, folds=fold)
    rng = np.random.default_rng(123)
    scores = rng.uniform(0, 100, size=len(board))
    draws = metrics.board_draws(board, n_boot=40, seed=99)

    bt = paired.bootstrap_within_task(draws, tp, {"s": scores})
    task_pos = {name: i for i, name in enumerate(draws.cluster_names)}

    undef_seen = 0
    for b in range(draws.n_boot):
        w = draws.W[b]
        # Expand mixed tasks by multiplicity
        task_mult = {t: int(w[task_pos[t]]) for t in tp.task_names}
        cred = paired.pair_credits(scores, tp)

        pair_vals = []
        task_vals = []
        cell_vals: dict[int, list[float]] = {i: [] for i in range(tp.n_cells)}
        for tc, t in enumerate(tp.task_names):
            m = task_mult[t]
            if m == 0:
                continue
            mask = tp.task_code == tc
            t_cred = cred[mask]
            task_vals.extend([float(t_cred.mean())] * m)
            for c_val, ci in zip(t_cred.tolist(), tp.cell_code[mask].tolist()):
                pair_vals.extend([c_val] * m)
                cell_vals[ci].extend([c_val] * m)

        if not task_vals:
            assert np.isnan(bt["task_equal"]["s"][b])
            assert np.isnan(bt["pair_equal"]["s"][b])
        else:
            assert bt["task_equal"]["s"][b] == pytest.approx(np.mean(task_vals))
            assert bt["pair_equal"]["s"][b] == pytest.approx(np.mean(pair_vals))

        if any(len(v) == 0 for v in cell_vals.values()):
            undef_seen += 1
            assert np.isnan(bt["balanced_12"]["s"][b])
        else:
            exp_bal = np.mean([np.mean(cell_vals[ci]) for ci in range(tp.n_cells)])
            assert bt["balanced_12"]["s"][b] == pytest.approx(exp_bal)

    assert undef_seen > 0
    assert bt["n_undef_bal12"] == undef_seen


def test_build_within_task_pairs_rejects_split_fold_and_scores_ties_half():
    board, fold = _synthetic_board({"t1": (1, 0, 1, 0), "t2": (0, 0, 0, 0)})
    bad_fold = fold.copy()
    bad_fold[0] = 99
    with pytest.raises(ValueError, match="multiple outer folds"):
        paired.build_within_task_pairs(board, folds=bad_fold)

    tp = paired.build_within_task_pairs(board, folds=fold)
    assert tp.n_mixed_tasks == 1
    assert tp.n_pairs == 4  # 2 failed x 2 passed
    const = np.full(len(board), 50.0)
    assert np.all(paired.pair_credits(const, tp) == 0.5)

    bad_scores = const.copy()
    bad_scores[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        paired.pair_credits(bad_scores, tp)


def test_release_data_invariants_and_consistency():
    res = paired.build(n_boot=200, seed=20261128, include_prefixes=True)
    ver = res["verification"]
    assert ver["n_runs"] == 660
    assert ver["n_tasks"] == 165
    assert ver["n_mixed_tasks"] == 68
    assert ver["n_pairs"] == 229
    assert ver["matches_expected_counts"] is True
    assert ver["outer_folds_uniform_within_task"] is True
    assert ver["k4_active_equals_all_runs"] is True

    pr = res["primary"]
    assert pr["n_mixed_tasks"] == 68
    assert pr["n_pairs"] == 229
    assert sum(pr["cell_counts"].values()) == 229
    assert pr["zero_cell_count"] == 0

    # Chance is identically 0.5 across all estimators
    for est in ("pair_equal", "task_equal", "balanced_12"):
        c_ent = pr["readers"]["chance"][est]
        assert c_ent["estimate"] == 0.5
        assert c_ent["ci_low"] == 0.5
        assert c_ent["ci_high"] == 0.5

    # balanced_12 equals mean of 6 model-pair means and 12 cell means (within rounding)
    for j in FRONT:
        for view in ("C2", "k4", "post"):
            ent = pr["readers"][f"{j}:{view}"]
            mp_vals = [v["estimate"] for v in ent["per_model_pair"].values()]
            cell_vals = [v["estimate"] for v in ent["per_directed_cell"].values()]
            assert ent["balanced_12"]["estimate"] == pytest.approx(np.mean(mp_vals), abs=2e-4)
            assert ent["balanced_12"]["estimate"] == pytest.approx(np.mean(cell_vals), abs=2e-4)

    # k4 prefix matches primary exactly under the same seed and draws
    k4 = res["prefixes"]["k4"]
    assert list(res["prefixes"].keys()) == [f"k{k}" for k in KS]
    assert k4["n_active_runs"] == 660
    assert k4["n_mixed_tasks"] == 68
    assert k4["n_pairs"] == 229
    for j in FRONT:
        for view in ("C2", "k4", "post"):
            assert k4["readers"][f"{j}:{view}"]["balanced_12"] == pr["readers"][f"{j}:{view}"]["balanced_12"]

    # Within-agent-model within-fold AUC matches paper.metrics directly
    board = load_boards()[TAUBENCH]
    fold = load_folds().outer_ids(board)
    agent_rate = paired.group_rate_reader(board.labels(), fold, board.agent_models())
    direct_wam = metrics.within_fold_auc(board.labels(), agent_rate, fold, group=board.agent_models())
    assert res["per_agent_primary"]["readers"]["agent_rate"]["within_agent_model_within_fold"]["estimate"] == pytest.approx(
        direct_wam, abs=1e-4
    )

    # C2 variation partition sums match totals
    cv = res["c2_variation"]
    assert cv["n_tasks_identical_c2_hash"] + cv["n_tasks_varying_c2_hash"] == cv["n_tasks_total"] == 165
    assert cv["n_mixed_tasks_identical_c2_hash"] + cv["n_mixed_tasks_varying_c2_hash"] == 68
    assert cv["n_pairs_identical_c2_hash"] + cv["n_pairs_varying_c2_hash"] == 229


def test_cli_outputs_valid_json():
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "paper.paired", "--n-boot", "25", "--no-prefixes"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["verification"]["n_mixed_tasks"] == 68
    assert payload["verification"]["n_pairs"] == 229
    assert payload["prefixes"] == {}
