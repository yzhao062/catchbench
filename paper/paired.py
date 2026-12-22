"""Within-task cross-agent failure discrimination on tau-bench (public saved scores).

Compares the three frontier judges (``gpt62sol``, ``claudeopus55``, ``gemini4neon``) at request-only
(``C2``), early prefix (``k=4``), and whole trace (``post``) on the exact same 660 tau-bench runs
(165 tasks x 4 agent models; 68 mixed-outcome tasks; 229 opposite-outcome within-task pairs).

Estimators for opposite-outcome within-task pairs (ties receive half credit, 0.5):

- ``pair_equal``: mean credit over all opposite-outcome within-task pairs.
- ``task_equal``: mean over mixed tasks of each task's mean opposite-outcome pair credit.
- ``balanced_12``: unweighted mean over all 6 unordered agent-model pairs and both failure
  directions within each (12 directed cells). Controls agent identity: any pure function of
  agent identity with a consistent ranking scores exactly 0.5. A bootstrap draw is marked
  undefined (``NaN``) when any of the 12 directed cells has zero drawn pairs.

Uncertainty uses the repository's shared domain-stratified task cluster bootstrap
(``paper.metrics.board_draws``: 10,000 draws, seed 20261128, tasks resampled within
``airline`` and ``retail``). Scores—including the fold-trained agent-only failure rate
(``paper.a1b.group_rate_reader``)—are held fixed across draws.

CLI::

    PYTHONPATH=src:. python -m paper.paired > paired.json
"""
from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import gzip
import itertools
import json
import sys
from dataclasses import dataclass

import numpy as np

from . import metrics
from .a1b import FRONT, group_rate_reader
from .boards import KS, TAUBENCH, Board, load_boards, load_folds
from .run_r3 import DATA, JUDGES, POST, load_answers

PRIMARY_K = 4
PRIMARY_VIEWS = ("C2", "k4", "post")
EXPECTED_MIXED_TASKS = 68
EXPECTED_PAIRS = 229
BOOTSTRAP_CHUNK = 2000


@dataclass(frozen=True)
class TaskPairs:
    """Opposite-outcome within-task cross-agent pairs for one survivor cohort."""

    task_names: tuple[str, ...]          # mixed task ids, sorted
    task_domains: tuple[str, ...]        # domain per mixed task
    agent_names: tuple[str, ...]         # all agent models, sorted
    model_pairs: tuple[tuple[str, str], ...]   # unordered agent pairs (a < b)
    cells: tuple[tuple[str, str], ...]   # directed cells (fail_agent, pass_agent)
    fail_idx: np.ndarray                 # board run indices (n_pairs,)
    pass_idx: np.ndarray                 # board run indices (n_pairs,)
    task_code: np.ndarray                # index into task_names (n_pairs,)
    cell_code: np.ndarray                # index into cells (n_pairs,)
    pair_code: np.ndarray                # index into model_pairs (n_pairs,)
    cell_counts: np.ndarray              # pairs per directed cell (n_cells,)
    task_pair_counts: np.ndarray         # pairs per mixed task (n_mixed_tasks,)
    active_idx: np.ndarray               # board run indices in cohort

    @property
    def n_mixed_tasks(self) -> int:
        return len(self.task_names)

    @property
    def n_pairs(self) -> int:
        return int(len(self.fail_idx))

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_model_pairs(self) -> int:
        return len(self.model_pairs)


def cell_label(fail_agent: str, pass_agent: str) -> str:
    return f"{fail_agent}_fail_vs_{pass_agent}_pass"


def model_pair_label(a: str, b: str) -> str:
    return f"{a}_vs_{b}"


def build_within_task_pairs(
    board: Board,
    active_idx: np.ndarray | None = None,
    folds: np.ndarray | None = None,
) -> TaskPairs:
    """Collect opposite-outcome cross-agent pairs within each tau-bench task."""
    if active_idx is None:
        active = np.arange(len(board), dtype=np.int64)
    else:
        active = np.asarray(active_idx, dtype=np.int64)
    active_set = set(active.tolist())

    agent_names = tuple(sorted({r.agent_model for r in board.runs}))
    model_pairs = tuple(itertools.combinations(agent_names, 2))
    cells = tuple(c for a, b in model_pairs for c in ((a, b), (b, a)))
    cell_pos = {c: i for i, c in enumerate(cells)}
    pair_pos = {mp: i for i, mp in enumerate(model_pairs)}

    by_task: dict[str, list[int]] = collections.defaultdict(list)
    domain_of: dict[str, str] = {}
    for i, r in enumerate(board.runs):
        by_task[r.group_str].append(i)
        domain_of[r.group_str] = r.domain

    if folds is not None:
        for t, idxs in by_task.items():
            fset = {int(folds[i]) for i in idxs}
            if len(fset) != 1:
                raise ValueError(f"task {t} spans multiple outer folds: {sorted(fset)}")

    task_names: list[str] = []
    task_domains: list[str] = []
    fail_idx: list[int] = []
    pass_idx: list[int] = []
    task_code: list[int] = []
    cell_code: list[int] = []
    pair_code: list[int] = []
    task_pair_counts: list[int] = []
    cell_counts = np.zeros(len(cells), dtype=np.int64)

    for t in sorted(by_task):
        surv = [i for i in by_task[t] if i in active_set]
        if len(surv) < 2:
            continue
        labels = {board.runs[i].label for i in surv}
        if len(labels) < 2:
            continue
        tc = len(task_names)
        task_names.append(t)
        task_domains.append(domain_of[t])
        cnt = 0
        surv_by_agent = {board.runs[i].agent_model: i for i in surv}
        for a, b in model_pairs:
            if a not in surv_by_agent or b not in surv_by_agent:
                continue
            ia, ib = surv_by_agent[a], surv_by_agent[b]
            la, lb = board.runs[ia].label, board.runs[ib].label
            if la == lb:
                continue
            if la == 1:
                fi, pi, fa, pa = ia, ib, a, b
            else:
                fi, pi, fa, pa = ib, ia, b, a
            ci = cell_pos[(fa, pa)]
            fail_idx.append(fi)
            pass_idx.append(pi)
            task_code.append(tc)
            cell_code.append(ci)
            pair_code.append(pair_pos[(a, b)])
            cell_counts[ci] += 1
            cnt += 1
        task_pair_counts.append(cnt)

    return TaskPairs(
        task_names=tuple(task_names),
        task_domains=tuple(task_domains),
        agent_names=agent_names,
        model_pairs=model_pairs,
        cells=cells,
        fail_idx=np.asarray(fail_idx, dtype=np.int64),
        pass_idx=np.asarray(pass_idx, dtype=np.int64),
        task_code=np.asarray(task_code, dtype=np.int64),
        cell_code=np.asarray(cell_code, dtype=np.int64),
        pair_code=np.asarray(pair_code, dtype=np.int64),
        cell_counts=cell_counts,
        task_pair_counts=np.asarray(task_pair_counts, dtype=np.int64),
        active_idx=active,
    )


def pair_credits(scores: np.ndarray, tp: TaskPairs) -> np.ndarray:
    """Credit per opposite-outcome pair: 1 if fail > pass, 0.5 on tie, 0 otherwise."""
    s = np.asarray(scores, dtype=np.float64)
    if tp.n_pairs == 0:
        return np.empty(0, dtype=np.float64)
    sf = s[tp.fail_idx]
    sp = s[tp.pass_idx]
    if not (np.isfinite(sf).all() and np.isfinite(sp).all()):
        raise ValueError("scores must be finite on all paired runs")
    return (sf > sp).astype(np.float64) + 0.5 * (sf == sp).astype(np.float64)


def _point_stats_from_credits(cred: np.ndarray, tp: TaskPairs) -> dict:
    """Exact point estimates for pair_equal, task_equal, cells, model_pairs, and balanced_12."""
    if tp.n_pairs == 0:
        return {
            "pair_equal": float("nan"),
            "task_equal": float("nan"),
            "balanced_12": float("nan"),
            "cells": np.full(tp.n_cells, np.nan),
            "model_pairs": np.full(tp.n_model_pairs, np.nan),
        }
    pair_eq = float(cred.mean())

    t_sum = np.bincount(tp.task_code, weights=cred, minlength=tp.n_mixed_tasks)
    t_mean = t_sum / tp.task_pair_counts
    task_eq = float(t_mean.mean())

    c_sum = np.bincount(tp.cell_code, weights=cred, minlength=tp.n_cells)
    c_mean = np.where(tp.cell_counts > 0, c_sum / np.where(tp.cell_counts > 0, tp.cell_counts, 1), np.nan)

    mp_mean = np.empty(tp.n_model_pairs, dtype=np.float64)
    for mp_i in range(tp.n_model_pairs):
        c0, c1 = c_mean[2 * mp_i], c_mean[2 * mp_i + 1]
        mp_mean[mp_i] = 0.5 * (c0 + c1) if (np.isfinite(c0) and np.isfinite(c1)) else np.nan

    bal12 = float(mp_mean.mean()) if np.isfinite(mp_mean).all() else float("nan")
    return {
        "pair_equal": pair_eq,
        "task_equal": task_eq,
        "balanced_12": bal12,
        "cells": c_mean,
        "model_pairs": mp_mean,
    }


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _summarize_value(point: float, draws: np.ndarray, ref: float | None = 0.5) -> dict:
    lo, hi = metrics.percentile_interval(draws, 0.95)
    n_undef = int(np.isnan(draws).sum())
    out = {
        "estimate": _round_opt(point),
        "ci_low": _round_opt(lo),
        "ci_high": _round_opt(hi),
        "n_undefined": n_undef,
        "n_valid": int(draws.size - n_undef),
    }
    if ref is not None:
        out["ci_excludes_0_5"] = bool(np.isfinite(lo) and np.isfinite(hi) and (lo > ref or hi < ref))
    return out


def _summarize_diff(pt_a: float, d_a: np.ndarray, pt_b: float, d_b: np.ndarray) -> dict:
    diff_draws = d_a - d_b
    lo, hi = metrics.percentile_interval(diff_draws, 0.95)
    n_undef = int(np.isnan(diff_draws).sum())
    return {
        "diff": _round_opt(pt_a - pt_b),
        "ci_low": _round_opt(lo),
        "ci_high": _round_opt(hi),
        "n_undefined": n_undef,
        "n_valid": int(diff_draws.size - n_undef),
        "ci_excludes_0": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0.0 or hi < 0.0)),
    }


def _round_opt(x: float | None, nd: int = 4) -> float | None:
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), nd)


def bootstrap_within_task(
    draws: metrics.BootDraws,
    tp: TaskPairs,
    score_map: dict[str, np.ndarray],
    chunk: int = BOOTSTRAP_CHUNK,
) -> dict:
    """Task-level paired bootstrap for all readers in ``score_map`` on cohort ``tp``.

    Returns both raw draw arrays (for paired diffs) and point estimates for
    ``pair_equal``, ``task_equal``, ``balanced_12``, ``model_pairs``, and ``cells``.
    """
    pos = {name: i for i, name in enumerate(draws.cluster_names)}
    task_cols = np.array([pos[t] for t in tp.task_names], dtype=np.int64)
    n_boot = draws.n_boot
    n_tasks = tp.n_mixed_tasks
    n_cells = tp.n_cells
    n_mp = tp.n_model_pairs

    # Task-level pair counts (for pair_equal) and task-by-cell pair counts (for balanced_12).
    task_cell_den = np.zeros((n_tasks, n_cells), dtype=np.float64)
    np.add.at(task_cell_den, (tp.task_code, tp.cell_code), 1.0)
    task_pair_den = tp.task_pair_counts.astype(np.float64)

    points: dict[str, dict] = {}
    task_pair_num: dict[str, np.ndarray] = {}
    task_mean_cred: dict[str, np.ndarray] = {}
    task_cell_num: dict[str, np.ndarray] = {}

    for name, scores in score_map.items():
        cred = pair_credits(scores, tp)
        points[name] = _point_stats_from_credits(cred, tp)
        tpn = np.bincount(tp.task_code, weights=cred, minlength=n_tasks).astype(np.float64)
        task_pair_num[name] = tpn
        task_mean_cred[name] = tpn / task_pair_den
        tcn = np.zeros((n_tasks, n_cells), dtype=np.float64)
        np.add.at(tcn, (tp.task_code, tp.cell_code), cred)
        task_cell_num[name] = tcn

    out_pair = {n: np.empty(n_boot, dtype=np.float64) for n in score_map}
    out_task = {n: np.empty(n_boot, dtype=np.float64) for n in score_map}
    out_bal12 = {n: np.empty(n_boot, dtype=np.float64) for n in score_map}
    out_mp = {n: np.empty((n_boot, n_mp), dtype=np.float64) for n in score_map}
    out_cells = {n: np.empty((n_boot, n_cells), dtype=np.float64) for n in score_map}
    n_undef_cells_any = 0
    n_undef_mixed = 0
    cell_undef_counts = np.zeros(n_cells, dtype=np.int64)
    mp_undef_counts = np.zeros(n_mp, dtype=np.int64)

    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        rows = slice(start, end)
        wt = draws.W[rows][:, task_cols].astype(np.float64)  # (B, n_tasks)

        # errstate: macOS Accelerate BLAS can raise spurious flags on finite matmul.
        with np.errstate(all="ignore"):
            den_task = wt.sum(axis=1)
            den_pair = wt @ task_pair_den
            den_cell = wt @ task_cell_den
            if not (np.isfinite(den_task).all() and np.isfinite(den_pair).all() and np.isfinite(den_cell).all()):
                raise FloatingPointError("non-finite denominators in within-task bootstrap")

            n_undef_mixed += int((den_task == 0).sum())
            cell_zero = den_cell == 0
            cell_undef_counts += cell_zero.sum(axis=0).astype(np.int64)
            any_cell_zero = cell_zero.any(axis=1)
            n_undef_cells_any += int(any_cell_zero.sum())

            mp_zero = np.empty((end - start, n_mp), dtype=bool)
            for mp_i in range(n_mp):
                mp_zero[:, mp_i] = cell_zero[:, 2 * mp_i] | cell_zero[:, 2 * mp_i + 1]
            mp_undef_counts += mp_zero.sum(axis=0).astype(np.int64)

            for name in score_map:
                num_pair = wt @ task_pair_num[name]
                num_task = wt @ task_mean_cred[name]
                num_cell = wt @ task_cell_num[name]
                if not (np.isfinite(num_pair).all() and np.isfinite(num_task).all() and np.isfinite(num_cell).all()):
                    raise FloatingPointError(f"non-finite concordance sums for {name}")

                out_pair[name][rows] = _safe_div(num_pair, den_pair)
                out_task[name][rows] = _safe_div(num_task, den_task)
                cell_vals = _safe_div(num_cell, den_cell)
                out_cells[name][rows] = cell_vals

                mp_vals = np.empty((end - start, n_mp), dtype=np.float64)
                for mp_i in range(n_mp):
                    mp_vals[:, mp_i] = np.where(
                        mp_zero[:, mp_i],
                        np.nan,
                        0.5 * (cell_vals[:, 2 * mp_i] + cell_vals[:, 2 * mp_i + 1]),
                    )
                out_mp[name][rows] = mp_vals
                out_bal12[name][rows] = np.where(any_cell_zero, np.nan, cell_vals.mean(axis=1))

    return {
        "points": points,
        "pair_equal": out_pair,
        "task_equal": out_task,
        "balanced_12": out_bal12,
        "model_pairs": out_mp,
        "cells": out_cells,
        "n_undef_bal12": int(n_undef_cells_any),
        "n_undef_mixed": int(n_undef_mixed),
        "cell_undef_counts": cell_undef_counts,
        "mp_undef_counts": mp_undef_counts,
    }


def evaluate_cohort(
    board: Board,
    tp: TaskPairs,
    draws: metrics.BootDraws,
    score_map: dict[str, np.ndarray],
    diff_specs: list[tuple[str, str]],
    include_breakdowns: bool = False,
) -> dict:
    """Summarize within-task concordance estimators and paired differences for one cohort."""
    bt = bootstrap_within_task(draws, tp, score_map)
    y_act = board.labels()[tp.active_idx]
    dom_counts = collections.Counter(tp.task_domains)

    readers_out = {}
    for name in score_map:
        pt = bt["points"][name]
        ent = {
            "pair_equal": _summarize_value(pt["pair_equal"], bt["pair_equal"][name]),
            "task_equal": _summarize_value(pt["task_equal"], bt["task_equal"][name]),
            "balanced_12": _summarize_value(pt["balanced_12"], bt["balanced_12"][name]),
        }
        if include_breakdowns:
            ent["per_model_pair"] = {
                model_pair_label(*mp): _summarize_value(pt["model_pairs"][i], bt["model_pairs"][name][:, i])
                for i, mp in enumerate(tp.model_pairs)
            }
            ent["per_directed_cell"] = {
                cell_label(*c): _summarize_value(pt["cells"][i], bt["cells"][name][:, i])
                for i, c in enumerate(tp.cells)
            }
        readers_out[name] = ent

    diffs_out: dict[str, dict] = {"pair_equal": {}, "task_equal": {}, "balanced_12": {}}
    for a, b in diff_specs:
        key = f"{a} - {b}"
        for est in ("pair_equal", "task_equal", "balanced_12"):
            diffs_out[est][key] = _summarize_diff(
                bt["points"][a][est], bt[est][a], bt["points"][b][est], bt[est][b]
            )

    return {
        "n_active_runs": int(len(tp.active_idx)),
        "n_failed_active": int(y_act.sum()),
        "n_mixed_tasks": tp.n_mixed_tasks,
        "mixed_tasks_by_domain": dict(sorted(dom_counts.items())),
        "n_pairs": tp.n_pairs,
        "min_cell_pairs": int(tp.cell_counts.min()) if tp.n_cells else 0,
        "max_cell_pairs": int(tp.cell_counts.max()) if tp.n_cells else 0,
        "zero_cell_count": int((tp.cell_counts == 0).sum()),
        "cell_counts": {cell_label(*c): int(tp.cell_counts[i]) for i, c in enumerate(tp.cells)},
        "n_undefined_draws_mixed": bt["n_undef_mixed"],
        "n_undefined_draws_balanced_12": bt["n_undef_bal12"],
        "cell_undefined_draws": {
            cell_label(*c): int(bt["cell_undef_counts"][i]) for i, c in enumerate(tp.cells)
        },
        "model_pair_undefined_draws": {
            model_pair_label(*mp): int(bt["mp_undef_counts"][i]) for i, mp in enumerate(tp.model_pairs)
        },
        "readers": readers_out,
        "diffs": diffs_out,
    }


def per_agent_summary(
    board: Board,
    fold: np.ndarray,
    draws: metrics.BootDraws,
    score_map: dict[str, np.ndarray],
) -> dict:
    """Per-agent pooled and within-fold AUCs, mean across agents, and pooled within-agent-model AUC."""
    y = board.labels()
    agents = board.agent_models()
    agent_names = sorted({r.agent_model for r in board.runs})
    all_idx = np.arange(len(board), dtype=np.int64)
    const_fold = np.zeros(len(board), dtype=np.int64)

    # Shared task-level bootstrap for pooled within-agent-model (within-fold) AUC
    pt_wam = metrics.Point(all_idx, y, fold, score_map, group=agents)
    bt_wam = metrics.bootstrap_point(draws, pt_wam)

    # Shared task-level bootstrap for pooled within-agent-model (constant fold) AUC
    pt_wam_pooled = metrics.Point(all_idx, y, const_fold, score_map, group=agents)
    bt_wam_pooled = metrics.bootstrap_point(draws, pt_wam_pooled)

    # Per-agent AUCs (pooled and within-fold) under the same task draws
    per_agent_bt_pooled = {}
    per_agent_bt_wf = {}
    agent_meta = {}
    for a in agent_names:
        idx_a = np.flatnonzero(agents == a)
        y_a = y[idx_a]
        sc_a = {n: s[idx_a] for n, s in score_map.items()}
        agent_meta[a] = {
            "n_runs": int(len(idx_a)),
            "n_failed": int(y_a.sum()),
            "fail_rate": _round_opt(float(y_a.mean())),
        }
        pt_ap = metrics.Point(idx_a, y_a, np.zeros(len(idx_a), dtype=np.int64), sc_a)
        pt_aw = metrics.Point(idx_a, y_a, fold[idx_a], sc_a)
        per_agent_bt_pooled[a] = metrics.bootstrap_point(draws, pt_ap)
        per_agent_bt_wf[a] = metrics.bootstrap_point(draws, pt_aw)

    out_readers = {}
    for name in score_map:
        pa_pooled = {}
        pa_wf = {}
        p_vals, w_vals = [], []
        for a in agent_names:
            pb_p = per_agent_bt_pooled[a][name]
            pb_w = per_agent_bt_wf[a][name]
            pa_pooled[a] = _summarize_value(pb_p.point, pb_p.draws)
            pa_wf[a] = _summarize_value(pb_w.point, pb_w.draws)
            p_vals.append(pb_p.point)
            w_vals.append(pb_w.point)
        mean_p_draws = np.mean([per_agent_bt_pooled[a][name].draws for a in agent_names], axis=0)
        mean_w_draws = np.mean([per_agent_bt_wf[a][name].draws for a in agent_names], axis=0)
        out_readers[name] = {
            "per_agent_pooled_auc": pa_pooled,
            "per_agent_within_fold_auc": pa_wf,
            "mean_agent_pooled_auc": _summarize_value(float(np.mean(p_vals)), mean_p_draws),
            "mean_agent_within_fold_auc": _summarize_value(float(np.mean(w_vals)), mean_w_draws),
            "pooled_within_agent_model_const_fold": _summarize_value(
                bt_wam_pooled[name].point, bt_wam_pooled[name].draws
            ),
            "within_agent_model_within_fold": _summarize_value(bt_wam[name].point, bt_wam[name].draws),
        }

    return {
        "agents": agent_meta,
        "n_pairs_within_agent_model_within_fold": int(pt_wam.pairs.n_pairs),
        "n_pairs_within_agent_model_const_fold": int(pt_wam_pooled.pairs.n_pairs),
        "readers": out_readers,
    }


def _load_c2_hashes() -> dict[str, str]:
    rows = json.loads(gzip.open(DATA / "request_hashes.json.gz", "rb").read())
    out = {}
    for corpus, view, _k, run_key, sha in rows:
        if corpus == TAUBENCH and view == "C2":
            if run_key in out:
                raise ValueError(f"duplicate C2 hash for {run_key}")
            out[run_key] = sha
    return out


def _load_c2_lengths() -> dict[str, tuple[int, int]]:
    rows = json.loads((DATA / "c2_lengths.json").read_text(encoding="utf-8"))["rows"]
    out = {}
    for corpus, run_key, tok, chars in rows:
        if corpus == TAUBENCH:
            if run_key in out:
                raise ValueError(f"duplicate C2 length for {run_key}")
            out[run_key] = (int(tok), int(chars))
    return out


def _task_variation_stats(task_groups: list[list[int]], scores: np.ndarray) -> dict:
    if not task_groups:
        return {"n_tasks": 0}
    ranges, sds, n_distinct = [], [], []
    n_var = 0
    for idxs in task_groups:
        vals = scores[idxs]
        rng = float(np.ptp(vals))
        sd = float(np.std(vals))
        nd = int(len(set(vals.tolist())))
        if rng > 0.0:
            n_var += 1
        ranges.append(rng)
        sds.append(sd)
        n_distinct.append(nd)
    hist = collections.Counter(n_distinct)
    return {
        "n_tasks": len(task_groups),
        "n_tasks_varying": n_var,
        "frac_tasks_varying": _round_opt(n_var / len(task_groups)),
        "mean_range": _round_opt(float(np.mean(ranges))),
        "median_range": _round_opt(float(np.median(ranges))),
        "max_range": _round_opt(float(np.max(ranges))),
        "mean_sd": _round_opt(float(np.mean(sds))),
        "distinct_score_count_hist": {str(k): int(hist[k]) for k in sorted(hist)},
    }


def _subset_pair_point(scores: np.ndarray, tp: TaskPairs, mask: np.ndarray) -> dict:
    n_pairs = int(mask.sum())
    if n_pairs == 0:
        return {"n_pairs": 0, "pair_equal": None, "task_equal": None, "balanced_12": None, "n_cells_present": 0}
    cred = pair_credits(scores, tp)[mask]
    tc = tp.task_code[mask]
    cc = tp.cell_code[mask]
    # Task equal over tasks present in subset
    t_present = sorted(set(tc.tolist()))
    t_means = [float(cred[tc == t].mean()) for t in t_present]
    # Cells present
    c_means = []
    for ci in range(tp.n_cells):
        cm = cc == ci
        if cm.any():
            c_means.append(float(cred[cm].mean()))
    bal12 = float(np.mean(c_means)) if len(c_means) == tp.n_cells else None
    return {
        "n_pairs": n_pairs,
        "n_tasks": len(t_present),
        "n_cells_present": len(c_means),
        "n_diff_score": int((cred != 0.5).sum()),
        "n_tie_score": int((cred == 0.5).sum()),
        "pair_equal": _round_opt(float(cred.mean())),
        "task_equal": _round_opt(float(np.mean(t_means))),
        "balanced_12": _round_opt(bal12),
    }


def c2_request_variation(
    board: Board,
    tp: TaskPairs,
    c2_scores: dict[str, np.ndarray],
    c2_statuses: dict[str, dict],
) -> dict:
    """Measure C2 request hash, length, and judge-score variation across agents per task."""
    c2_hashes = _load_c2_hashes()
    c2_lengths = _load_c2_lengths()

    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(board.runs):
        by_task[r.group_str].append(i)

    all_tasks = sorted(by_task)
    mixed_set = set(tp.task_names)
    ident_hash_tasks = [t for t in all_tasks if len({c2_hashes[board.runs[i].key_str] for i in by_task[t]}) == 1]
    vary_hash_tasks = [t for t in all_tasks if t not in set(ident_hash_tasks)]
    ident_mixed = [t for t in ident_hash_tasks if t in mixed_set]
    vary_mixed = [t for t in vary_hash_tasks if t in mixed_set]
    len_vary_tasks = sum(len({c2_lengths[board.runs[i].key_str] for i in by_task[t]}) > 1 for t in all_tasks)

    pair_same_hash = np.array(
        [
            c2_hashes[board.runs[fi].key_str] == c2_hashes[board.runs[pi].key_str]
            for fi, pi in zip(tp.fail_idx.tolist(), tp.pass_idx.tolist())
        ],
        dtype=bool,
    )
    pair_diff_hash = ~pair_same_hash

    judges_out = {}
    for j in FRONT:
        sc = c2_scores[j]
        st = c2_statuses[j]
        st_counts = collections.Counter(st[(TAUBENCH, None, r.key_str)] for r in board.runs)
        inv_keys = sorted(r.key_str for r in board.runs if st[(TAUBENCH, None, r.key_str)] == "invalid_50")
        judges_out[j] = {
            "parse_status_counts": dict(sorted(st_counts.items())),
            "invalid_50_keys": inv_keys,
            "all_tasks": _task_variation_stats([by_task[t] for t in all_tasks], sc),
            "mixed_tasks": _task_variation_stats([by_task[t] for t in tp.task_names], sc),
            "identical_hash_all_tasks": _task_variation_stats([by_task[t] for t in ident_hash_tasks], sc),
            "varying_hash_all_tasks": _task_variation_stats([by_task[t] for t in vary_hash_tasks], sc),
            "identical_hash_mixed_tasks": _task_variation_stats([by_task[t] for t in ident_mixed], sc),
            "varying_hash_mixed_tasks": _task_variation_stats([by_task[t] for t in vary_mixed], sc),
            "pairs_all": _subset_pair_point(sc, tp, np.ones(tp.n_pairs, dtype=bool)),
            "pairs_identical_hash": _subset_pair_point(sc, tp, pair_same_hash),
            "pairs_varying_hash": _subset_pair_point(sc, tp, pair_diff_hash),
        }

    return {
        "n_tasks_total": len(all_tasks),
        "n_tasks_identical_c2_hash": len(ident_hash_tasks),
        "n_tasks_varying_c2_hash": len(vary_hash_tasks),
        "n_tasks_varying_c2_length": int(len_vary_tasks),
        "n_mixed_tasks_identical_c2_hash": len(ident_mixed),
        "n_mixed_tasks_varying_c2_hash": len(vary_mixed),
        "n_pairs_total": tp.n_pairs,
        "n_pairs_identical_c2_hash": int(pair_same_hash.sum()),
        "n_pairs_varying_c2_hash": int(pair_diff_hash.sum()),
        "judges": judges_out,
    }


def _agent_fold_rate_summary(board: Board, fold: np.ndarray, agent_rate: np.ndarray) -> dict:
    agents = board.agent_models()
    agent_names = sorted({r.agent_model for r in board.runs})
    per_fold = {}
    orders = []
    for f in sorted(set(fold.tolist())):
        vals = {a: float(agent_rate[(fold == f) & (agents == a)][0]) for a in agent_names}
        order = [a for a, _ in sorted(vals.items(), key=lambda kv: kv[1])]
        orders.append(tuple(order))
        per_fold[str(int(f))] = {
            "rates": {a: _round_opt(v) for a, v in vals.items()},
            "ascending_order": order,
        }
    return {
        "per_fold": per_fold,
        "n_distinct_rankings": len(set(orders)),
    }


def _view_array(board: Board, score_dict: dict, k, name: str, required_idx: np.ndarray) -> np.ndarray:
    arr = np.full(len(board), np.nan, dtype=np.float64)
    missing = 0
    for i in required_idx.tolist():
        key = (TAUBENCH, k, board.runs[i].key_str)
        if key not in score_dict:
            missing += 1
        else:
            arr[i] = score_dict[key]
    if missing:
        raise ValueError(f"{name} missing {missing} scores at k={k!r}")
    return arr


def build(n_boot: int = metrics.N_BOOT, seed: int = metrics.SEED, include_prefixes: bool = True) -> dict:
    """Compute the full tau-bench within-task paired analysis from public saved scores."""
    boards, folds_obj = load_boards(), load_folds()
    board = boards[TAUBENCH]
    fold = folds_obj.outer_ids(board)
    y = board.labels()
    agents = board.agent_models()
    agent_names = sorted({r.agent_model for r in board.runs})
    draws = metrics.board_draws(board, n_boot=n_boot, seed=seed)

    # Fixed baseline scores
    agent_rate = group_rate_reader(y, fold, agents)
    chance = np.full(len(board), 0.5, dtype=np.float64)

    # Load frontier judge scores and parse statuses
    full_scores, full_statuses = {}, {}
    c2_scores_raw, c2_statuses = {}, {}
    for j in FRONT:
        full_scores[j], full_statuses[j] = load_answers(JUDGES[j], "full")
        c2_scores_raw[j], c2_statuses[j] = load_answers(JUDGES[j], "C2")

    all_idx = np.arange(len(board), dtype=np.int64)
    idx_k4 = board.active(PRIMARY_K, strict=True)
    if not np.array_equal(idx_k4, all_idx):
        raise ValueError("expected all 660 tau-bench runs to survive k=4")

    tp_primary = build_within_task_pairs(board, all_idx, folds=fold)
    if tp_primary.n_mixed_tasks != EXPECTED_MIXED_TASKS or tp_primary.n_pairs != EXPECTED_PAIRS:
        raise ValueError(
            f"expected {EXPECTED_MIXED_TASKS} mixed tasks and {EXPECTED_PAIRS} pairs, "
            f"got {tp_primary.n_mixed_tasks} and {tp_primary.n_pairs}"
        )

    c2_arr = {j: _view_array(board, c2_scores_raw[j], None, f"{j}:C2", all_idx) for j in FRONT}
    k4_arr = {j: _view_array(board, full_scores[j], PRIMARY_K, f"{j}:k4", all_idx) for j in FRONT}
    post_arr = {j: _view_array(board, full_scores[j], POST, f"{j}:post", all_idx) for j in FRONT}

    primary_scores: dict[str, np.ndarray] = {}
    primary_diffs: list[tuple[str, str]] = []
    for j in FRONT:
        primary_scores[f"{j}:C2"] = c2_arr[j]
        primary_scores[f"{j}:k4"] = k4_arr[j]
        primary_scores[f"{j}:post"] = post_arr[j]
        primary_diffs.extend([
            (f"{j}:k4", f"{j}:C2"),
            (f"{j}:post", f"{j}:C2"),
            (f"{j}:post", f"{j}:k4"),
            (f"{j}:C2", "agent_rate"),
            (f"{j}:k4", "agent_rate"),
            (f"{j}:post", "agent_rate"),
        ])
    primary_scores["agent_rate"] = agent_rate
    primary_scores["chance"] = chance
    primary_diffs.append(("agent_rate", "chance"))

    primary_eval = evaluate_cohort(
        board, tp_primary, draws, primary_scores, primary_diffs, include_breakdowns=True
    )
    per_agent = per_agent_summary(board, fold, draws, primary_scores)
    variation = c2_request_variation(board, tp_primary, c2_arr, c2_statuses)

    # Parse failure counts (invalid_50) across all views/prefixes
    invalid_50_counts = {}
    for j in FRONT:
        row = {
            "C2": sum(c2_statuses[j][(TAUBENCH, None, r.key_str)] == "invalid_50" for r in board.runs),
        }
        for p in KS + (POST,):
            idx_p = all_idx if p == POST else board.active(p, strict=True)
            row[f"k{p}" if isinstance(p, int) else POST] = sum(
                full_statuses[j][(TAUBENCH, p, board.runs[i].key_str)] == "invalid_50" for i in idx_p
            )
        invalid_50_counts[j] = row

    prefixes_out = {}
    if include_prefixes:
        for k in KS:
            idx_k = board.active(k, strict=True)
            tp_k = build_within_task_pairs(board, idx_k, folds=fold)
            k_tag = f"k{k}"
            sc_k: dict[str, np.ndarray] = {}
            diffs_k: list[tuple[str, str]] = []
            for j in FRONT:
                sc_k[f"{j}:C2"] = c2_arr[j]
                sc_k[f"{j}:{k_tag}"] = _view_array(board, full_scores[j], k, f"{j}:{k_tag}", idx_k)
                sc_k[f"{j}:post"] = post_arr[j]
                diffs_k.extend([
                    (f"{j}:{k_tag}", f"{j}:C2"),
                    (f"{j}:post", f"{j}:C2"),
                    (f"{j}:post", f"{j}:{k_tag}"),
                    (f"{j}:{k_tag}", "agent_rate"),
                    (f"{j}:post", "agent_rate"),
                    (f"{j}:C2", "agent_rate"),
                ])
            sc_k["agent_rate"] = agent_rate
            sc_k["chance"] = chance
            diffs_k.append(("agent_rate", "chance"))
            prefixes_out[k_tag] = evaluate_cohort(
                board, tp_k, draws, sc_k, diffs_k, include_breakdowns=False
            )

    return {
        "metadata": {
            "corpus": TAUBENCH,
            "data_source": "release_saved_scores_only",
            "judges": list(FRONT),
            "agents": agent_names,
            "model_pairs": [model_pair_label(*mp) for mp in tp_primary.model_pairs],
            "directed_cells": [cell_label(*c) for c in tp_primary.cells],
            "primary_views": list(PRIMARY_VIEWS),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "bootstrap": "domain-stratified task cluster bootstrap (paper.metrics.board_draws); fixed scores",
            "undefined_rule": (
                "balanced_12 is NaN on any bootstrap draw where at least one of the 12 directed "
                "(fail_agent, pass_agent) cells has zero drawn pairs; percentile 95% CIs drop NaNs "
                "and report n_undefined and n_valid."
            ),
            "ties": "half credit (0.5)",
            "agent_rate": "out-of-fold agent_model failure rate (paper.a1b.group_rate_reader), held fixed across draws",
        },
        "verification": {
            "n_runs": int(len(board)),
            "n_failed": int(y.sum()),
            "n_tasks": int(len({r.group_str for r in board.runs})),
            "n_mixed_tasks": tp_primary.n_mixed_tasks,
            "n_pairs": tp_primary.n_pairs,
            "expected_mixed_tasks": EXPECTED_MIXED_TASKS,
            "expected_pairs": EXPECTED_PAIRS,
            "matches_expected_counts": (
                tp_primary.n_mixed_tasks == EXPECTED_MIXED_TASKS and tp_primary.n_pairs == EXPECTED_PAIRS
            ),
            "outer_folds_uniform_within_task": True,
            "k4_active_equals_all_runs": True,
            "invalid_50_counts": invalid_50_counts,
            "agent_fold_rates": _agent_fold_rate_summary(board, fold, agent_rate),
        },
        "per_agent_primary": per_agent,
        "primary": primary_eval,
        "c2_variation": variation,
        "prefixes": prefixes_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="tau-bench within-task cross-agent paired analysis")
    parser.add_argument("--n-boot", type=int, default=metrics.N_BOOT, help="bootstrap draws (default: 10000)")
    parser.add_argument("--seed", type=int, default=metrics.SEED, help="RNG seed (default: 20261128)")
    parser.add_argument("--indent", type=int, default=2, help="JSON indent (default: 2)")
    parser.add_argument("--no-prefixes", action="store_true", help="skip secondary matched-survivor prefixes")
    args = parser.parse_args(argv)

    result = build(n_boot=args.n_boot, seed=args.seed, include_prefixes=not args.no_prefixes)
    json.dump(result, sys.stdout, indent=args.indent)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
