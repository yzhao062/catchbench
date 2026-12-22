"""Training-budget sweep (1, 2, 5, 10, 20%) for C2, LIVE, and POST on the three frontier judges.

    python -m paper.budget                  # write full JSON report to stdout
    python -m paper.budget --n-boot 2000    # override task-clustered bootstrap draws

Uses ``paper.m2.replay`` verbatim for every point estimate and validates the 5% budget against
``paper/golden/m2_six_judges.json`` (LIVE) and ``paper/golden/alert_reference.json`` (POST).
Includes a POST tie-isolation diagnostic decomposing the gap between exact M2 replay and a
randomized raw-score threshold fit on training passes only, and paired task-clustered bootstrap
uncertainty (recalibrating grouped outer folds on each draw via a vectorized implementation
verified against ``paper.m2.replay``).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import m2, metrics
from .boards import Board, Folds, load_boards, load_folds
from .run_r3 import CORPORA, JUDGES, KS, POST, load_answers

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"

BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20)
FRONTIER_JUDGES = ("gpt62sol", "claudeopus55", "gemini4neon")
MODES = ("C2", "LIVE", "POST")
DEFAULT_N_BOOT = 2000
SEED = metrics.SEED
BATCH_SIZE = 500


def budget_key(b: float) -> str:
    return f"{b:g}"


@dataclass(frozen=True)
class Inputs:
    boards: dict[str, Board]
    folds: Folds
    full: dict[str, dict]
    c2: dict[str, dict]


def load_inputs(judges=FRONTIER_JUDGES) -> Inputs:
    boards, folds = load_boards(), load_folds()
    full = {j: load_answers(JUDGES[j], "full")[0] for j in judges}
    c2 = {j: load_answers(JUDGES[j], "C2")[0] for j in judges}
    return Inputs(boards=boards, folds=folds, full=full, c2=c2)


def build_delivered(board: Board, inputs: Inputs, judge: str, mode: str):
    """Return ``(delivered, ks)`` for one (corpus, judge, mode); require complete coverage."""
    corpus = board.corpus
    if mode == "C2":
        score = inputs.c2[judge]
        ks = KS
        delivered = [[(k, score[(corpus, None, r.key_str)]) for k in KS if r.n_steps > k] for r in board.runs]
    elif mode == "LIVE":
        score = inputs.full[judge]
        ks = KS
        delivered = [[(k, score[(corpus, k, r.key_str)]) for k in KS if r.n_steps > k] for r in board.runs]
    elif mode == "POST":
        score = inputs.full[judge]
        ks = (POST,)
        delivered = [[(POST, score[(corpus, POST, r.key_str)])] for r in board.runs]
    else:
        raise ValueError(f"unknown mode: {mode!r}")
    return delivered, ks


def _fold_diagnostics(cutoffs: dict, budget: float) -> dict:
    folds_out = {}
    infeasible = []
    tot_succ = 0
    tot_alert = 0
    for f in sorted(cutoffs):
        c = cutoffs[f]
        n_succ = int(c["n_successful_calibration"])
        n_al = int(c["calibration_successful_alerted"])
        is_inf = c["cutoff"] is None
        if is_inf:
            infeasible.append(int(f))
        tot_succ += n_succ
        tot_alert += n_al
        folds_out[str(f)] = {
            "cutoff": c["cutoff"],
            "feasible": not is_inf,
            "n_successful_calibration": n_succ,
            "calibration_successful_alerted": n_al,
            "calibration_budget_cap": budget * n_succ,
            "calibration_fpr": (n_al / n_succ) if n_succ else None,
        }
    return {
        "n_folds": len(cutoffs),
        "n_infeasible_folds": len(infeasible),
        "infeasible_folds": infeasible,
        "calibration_successful_total": tot_succ,
        "calibration_successful_alerted_total": tot_alert,
        "calibration_fpr_pooled": (tot_alert / tot_succ) if tot_succ else None,
        "fold_cutoffs": folds_out,
    }


def _summarize_single_look(board: Board, delivered, alert_k) -> dict:
    y = [r.label for r in board.runs]
    out = {}
    for lab, name in ((0, "successful"), (1, "failed")):
        idx = [i for i in range(len(y)) if y[i] == lab]
        n_alerted = sum(1 for i in idx if alert_k[i] is not None)
        out[name] = {
            "n_runs": len(idx),
            "n_with_score": sum(1 for i in idx if delivered[i]),
            "n_alerted": n_alerted,
            "fraction_alerted": n_alerted / len(idx),
        }
    return out


def _summarize_cell(board: Board, delivered, alert_k, cutoffs: dict, budget: float, mode: str) -> dict:
    if mode == "LIVE":
        s = m2.summarize(board, delivered, alert_k)
        failed, succ = s["failed"], s["successful"]
        lead = {
            "failed_decisions_remaining_median": failed["decisions_remaining_median"],
            "failed_decisions_remaining_mean": failed["decisions_remaining_mean"],
            "failed_alert_k_counts": failed["alert_k_counts"],
            "successful_decisions_remaining_median": succ["decisions_remaining_median"],
            "successful_decisions_remaining_mean": succ["decisions_remaining_mean"],
            "successful_alert_k_counts": succ["alert_k_counts"],
        }
    else:
        s = _summarize_single_look(board, delivered, alert_k)
        failed, succ = s["failed"], s["successful"]
        lead = None
    return {
        "tp": int(failed["n_alerted"]),
        "n_failed": int(failed["n_runs"]),
        "n_failed_with_score": int(failed["n_with_score"]),
        "tpr": float(failed["fraction_alerted"]),
        "fp": int(succ["n_alerted"]),
        "n_successful": int(succ["n_runs"]),
        "n_successful_with_score": int(succ["n_with_score"]),
        "fpr": float(succ["fraction_alerted"]),
        "lead_time": lead,
        **_fold_diagnostics(cutoffs, budget),
        "_raw_summary": s,
        "_raw_cutoffs": cutoffs,
    }


def run_sweep(inputs: Inputs, budgets=BUDGETS, judges=FRONTIER_JUDGES, modes=MODES):
    """Run ``paper.m2.replay`` verbatim across corpora, modes, judges, and budgets."""
    sweep = {}
    raw_ref = {}
    for corpus in CORPORA:
        board = inputs.boards[corpus]
        fold = inputs.folds.outer_ids(board)
        sweep[corpus] = {}
        raw_ref[corpus] = {}
        for mode in modes:
            sweep[corpus][mode] = {}
            raw_ref[corpus][mode] = {}
            for judge in judges:
                delivered, ks = build_delivered(board, inputs, judge, mode)
                sweep[corpus][mode][judge] = {}
                raw_ref[corpus][mode][judge] = {}
                for b in budgets:
                    bk = budget_key(b)
                    alert_k, cutoffs = m2.replay(board, fold, delivered, inputs.folds.n_folds, budget=b, ks=ks)
                    cell = _summarize_cell(board, delivered, alert_k, cutoffs, b, mode)
                    raw_ref[corpus][mode][judge][bk] = (cell.pop("_raw_summary"), cell.pop("_raw_cutoffs"))
                    sweep[corpus][mode][judge][bk] = cell
    return sweep, raw_ref


def validate_golden(raw_ref: dict, judges=FRONTIER_JUDGES) -> dict:
    """Validate the 5% C2, LIVE and POST cells against ``paper/golden/``."""
    req = json.loads((GOLDEN / "extra_numbers_d.json").read_text())["d"]
    m2_gold = json.loads((GOLDEN / "m2_six_judges.json").read_text(encoding="utf-8"))
    ar_gold = json.loads((GOLDEN / "alert_reference.json").read_text(encoding="utf-8"))
    mismatches = []
    checks = 0
    for corpus in CORPORA:
        for judge in judges:
            summary, _ = raw_ref[corpus]["C2"][judge]["0.05"]
            for cls in ("successful", "failed"):
                checks += 1
                if summary[cls]["n_alerted"] != req[corpus][judge+"|C2"][cls]["n_alerted"]:
                    mismatches.append(f"{corpus}/C2/{judge}/{cls} differs from extra_numbers_d.json")
            # LIVE vs m2_six_judges.json
            got_sum, got_cut = raw_ref[corpus]["LIVE"][judge]["0.05"]
            want_sum = m2_gold[corpus][judge]["summary"]
            want_cut = m2_gold[corpus][judge]["fold_cutoffs"]
            got_sum_json = json.loads(json.dumps(got_sum))
            got_cut_json = json.loads(json.dumps(got_cut))
            checks += 1
            if got_sum_json != want_sum:
                mismatches.append(f"{corpus}/LIVE/{judge}/summary differs from m2_six_judges.json")
            checks += 1
            if got_cut_json != want_cut:
                mismatches.append(f"{corpus}/LIVE/{judge}/fold_cutoffs differs from m2_six_judges.json")

            # POST vs alert_reference.json (finished_trace)
            got_post_sum, got_post_cut = raw_ref[corpus]["POST"][judge]["0.05"]
            want_ft = ar_gold[corpus][judge]["finished_trace"]
            for cls in ("successful", "failed"):
                checks += 1
                got_cls = {k: got_post_sum[cls][k] for k in ("n_runs", "n_alerted", "fraction_alerted")}
                if got_cls != want_ft[cls]:
                    mismatches.append(f"{corpus}/POST/{judge}/{cls} differs from alert_reference.json")
            checks += 1
            if json.loads(json.dumps(got_post_cut)) != want_ft["fold_cutoffs"]:
                mismatches.append(f"{corpus}/POST/{judge}/fold_cutoffs differs from alert_reference.json")

    return {
        "ok": len(mismatches) == 0,
        "checks": checks,
        "mismatches": mismatches,
        "golden_files": ["paper/golden/extra_numbers_d.json", "paper/golden/m2_six_judges.json", "paper/golden/alert_reference.json"],
    }


# ---------------------------------------------------------------------------
# POST tie-isolation diagnostics
# ---------------------------------------------------------------------------

def _raw_post_threshold_fold(scores: np.ndarray, y: np.ndarray, calib: np.ndarray, held: np.ndarray, budget: float):
    """Fit randomized / conservative / inclusive raw-score thresholds on training passes only."""
    cs_idx = calib[y[calib] == 0]
    cs_scores = scores[cs_idx]
    n_succ = len(cs_scores)
    target = budget * n_succ
    uniq_desc = np.sort(np.unique(cs_scores))[::-1]
    counts = np.array([int(np.sum(cs_scores == u)) for u in uniq_desc], dtype=np.int64)
    cum = np.cumsum(counts)
    above = cum - counts

    hit = np.flatnonzero(cum >= target)
    j = int(hit[0]) if hit.size else len(uniq_desc) - 1
    thr = float(uniq_desc[j])
    n_above = int(above[j])
    n_at = int(counts[j])
    p_rand = float((target - n_above) / n_at) if n_at > 0 else 0.0
    p_rand = min(1.0, max(0.0, p_rand))
    p_cons = 1.0 if cum[j] <= target else 0.0

    hs = scores[held]
    hy = y[held]
    is_above = hs > thr
    is_at = hs == thr
    f_above = int(np.sum(is_above & (hy == 1)))
    f_at = int(np.sum(is_at & (hy == 1)))
    s_above = int(np.sum(is_above & (hy == 0)))
    s_at = int(np.sum(is_at & (hy == 0)))

    return {
        "threshold": thr,
        "boundary_prob": p_rand,
        "conservative_includes_boundary": bool(p_cons == 1.0),
        "n_successful_calibration": n_succ,
        "target_successful": float(target),
        "calib_succ_above": n_above,
        "calib_succ_at": n_at,
        "calib_succ_rand_expected": float(n_above + p_rand * n_at),
        "calib_succ_conservative": int(n_above + (n_at if p_cons == 1.0 else 0)),
        "held_failed_above": f_above,
        "held_failed_at": f_at,
        "held_succ_above": s_above,
        "held_succ_at": s_at,
        "tp_rand": float(f_above + p_rand * f_at),
        "fp_rand": float(s_above + p_rand * s_at),
        "tp_cons": int(f_above + (f_at if p_cons == 1.0 else 0)),
        "fp_cons": int(s_above + (s_at if p_cons == 1.0 else 0)),
        "tp_incl": int(f_above + f_at),
        "fp_incl": int(s_above + s_at),
    }


def _aggregate_post_m2(y: np.ndarray, alert_k, cutoffs: dict) -> dict:
    n_f = int(np.sum(y == 1))
    n_s = int(np.sum(y == 0))
    tp = int(sum(1 for i, a in enumerate(alert_k) if a is not None and y[i] == 1))
    fp = int(sum(1 for i, a in enumerate(alert_k) if a is not None and y[i] == 0))
    inf = [int(f) for f, c in sorted(cutoffs.items()) if c["cutoff"] is None]
    return {
        "tp": tp,
        "n_failed": n_f,
        "tpr": tp / n_f,
        "fp": fp,
        "n_successful": n_s,
        "fpr": fp / n_s,
        "n_infeasible_folds": len(inf),
        "infeasible_folds": inf,
        "calibration_successful_alerted_total": int(sum(c["calibration_successful_alerted"] for c in cutoffs.values())),
        "calibration_successful_total": int(sum(c["n_successful_calibration"] for c in cutoffs.values())),
    }


def run_post_tie_diagnostics(inputs: Inputs, budgets=BUDGETS, judges=FRONTIER_JUDGES) -> dict:
    """Decompose POST alerts into failed-candidate, M2 leave-group-out rank, and tie-mass effects."""
    out = {}
    for corpus in CORPORA:
        board = inputs.boards[corpus]
        fold = inputs.folds.outer_ids(board)
        y = board.labels()
        n_f = int(np.sum(y == 1))
        n_s = int(np.sum(y == 0))
        out[corpus] = {}
        for judge in judges:
            delivered, ks = build_delivered(board, inputs, judge, "POST")
            scores = np.array([d[0][1] for d in delivered], dtype=np.float64)
            top = float(np.max(scores))
            top_succ = int(np.sum((scores == top) & (y == 0)))
            top_fail = int(np.sum((scores == top) & (y == 1)))
            top_by_fold = {
                str(f): {
                    "calib_succ_at_top": int(np.sum((fold != f) & (y == 0) & (scores == top))),
                    "n_successful_calibration": int(np.sum((fold != f) & (y == 0))),
                }
                for f in range(inputs.folds.n_folds)
            }
            by_budget = {}
            for b in budgets:
                bk = budget_key(b)
                ak_all, cut_all = m2.replay(board, fold, delivered, inputs.folds.n_folds,
                                            budget=b, ks=ks, candidates="all")
                ak_po, cut_po = m2.replay(board, fold, delivered, inputs.folds.n_folds,
                                          budget=b, ks=ks, candidates="passed")
                m2_all = _aggregate_post_m2(y, ak_all, cut_all)
                m2_po = _aggregate_post_m2(y, ak_po, cut_po)

                per_fold = {}
                tp_r = fp_r = 0.0
                tp_c = fp_c = tp_i = fp_i = 0
                f_at_tot = s_at_tot = 0
                for f in range(inputs.folds.n_folds):
                    calib = np.flatnonzero(fold != f)
                    held = np.flatnonzero(fold == f)
                    fd = _raw_post_threshold_fold(scores, y, calib, held, b)
                    fd["m2_all_cutoff"] = cut_all[f]["cutoff"]
                    fd["m2_passed_only_cutoff"] = cut_po[f]["cutoff"]
                    per_fold[str(f)] = fd
                    tp_r += fd["tp_rand"]
                    fp_r += fd["fp_rand"]
                    tp_c += fd["tp_cons"]
                    fp_c += fd["fp_cons"]
                    tp_i += fd["tp_incl"]
                    fp_i += fd["fp_incl"]
                    f_at_tot += fd["held_failed_at"]
                    s_at_tot += fd["held_succ_at"]

                rand = {"expected_tp": tp_r, "n_failed": n_f, "expected_tpr": tp_r / n_f,
                        "expected_fp": fp_r, "n_successful": n_s, "expected_fpr": fp_r / n_s,
                        "held_failed_at_boundary": f_at_tot, "held_succ_at_boundary": s_at_tot}
                cons = {"tp": tp_c, "n_failed": n_f, "tpr": tp_c / n_f,
                        "fp": fp_c, "n_successful": n_s, "fpr": fp_c / n_s}
                incl = {"tp": tp_i, "n_failed": n_f, "tpr": tp_i / n_f,
                        "fp": fp_i, "n_successful": n_s, "fpr": fp_i / n_s}

                by_budget[bk] = {
                    "m2_all_candidates": m2_all,
                    "m2_passed_only": m2_po,
                    "raw_threshold_conservative": cons,
                    "raw_threshold_randomized": rand,
                    "raw_threshold_inclusive": incl,
                    "mechanism_deltas": {
                        "tie_mass_rand_minus_cons": {
                            "tpr": rand["expected_tpr"] - cons["tpr"],
                            "fpr": rand["expected_fpr"] - cons["fpr"],
                        },
                        "m2_rank_passed_only_minus_cons": {
                            "tpr": m2_po["tpr"] - cons["tpr"],
                            "fpr": m2_po["fpr"] - cons["fpr"],
                        },
                        "m2_candidates_all_minus_passed_only": {
                            "tpr": m2_all["tpr"] - m2_po["tpr"],
                            "fpr": m2_all["fpr"] - m2_po["fpr"],
                        },
                        "total_rand_minus_m2_all": {
                            "tpr": rand["expected_tpr"] - m2_all["tpr"],
                            "fpr": rand["expected_fpr"] - m2_all["fpr"],
                        },
                    },
                    "per_fold": per_fold,
                }

            out[corpus][judge] = {
                "top_score": {
                    "value": top,
                    "successful": top_succ,
                    "failed": top_fail,
                    "successful_rate": top_succ / n_s,
                    "failed_rate": top_fail / n_f,
                    "per_fold_calibration": top_by_fold,
                },
                "by_budget": by_budget,
            }
    return out


# ---------------------------------------------------------------------------
# Fast vectorized weighted grouped-fold replay (verified against paper.m2.replay)
# ---------------------------------------------------------------------------

@dataclass
class _FoldCache:
    fold_id: int
    calib_idx: np.ndarray        # board indices of calibration runs (n_c,)
    calib_y: np.ndarray          # labels of calibration runs (n_c,)
    calib_has_deliv: np.ndarray  # bool (n_c,)
    cs_pos: np.ndarray           # positions in calib_idx where label == 0 (n_cs,)
    cs_idx: np.ndarray           # board indices of successful calibration runs (n_cs,)
    held_idx: np.ndarray         # board indices of held-out runs (n_h,)
    held_y: np.ndarray           # labels of held-out runs (n_h,)
    avail_cs: np.ndarray         # (n_cs, n_looks) float64
    ge_cs: np.ndarray            # (n_cs, n_cols) float64
    look_specs: list             # per look: (k_pos, c_pos, col_idx, group_cs_members, group_cs_ge_members)
    held_look_mat: np.ndarray    # (n_h, n_looks) int64 col_idx (-1 if not delivered)
    n_looks: int
    # Exact tie-isolated POST raw-score arrays (only populated when n_looks == 1)
    post_cs_bin: np.ndarray | None = None
    post_h_bin: np.ndarray | None = None
    post_h_fail: np.ndarray | None = None
    post_h_succ: np.ndarray | None = None


def prepare_fold_caches(board: Board, fold: np.ndarray, delivered, n_folds: int, ks) -> list[_FoldCache]:
    y = board.labels()
    groups = board.group_strs()
    ks_list = list(ks)
    k_to_pos = {k: p for p, k in enumerate(ks_list)}
    n_looks = len(ks_list)

    # Precompute unique sorted scores per look across the board
    look_scores: list[list[float]] = [[] for _ in range(n_looks)]
    run_score_map = []
    for d in delivered:
        m = {}
        for k, s in d:
            p = k_to_pos[k]
            look_scores[p].append(s)
            m[p] = s
        run_score_map.append(m)

    uniq_by_look = [np.sort(np.unique(np.asarray(ls, dtype=np.float64))) if ls else np.empty(0) for ls in look_scores]
    offsets = []
    cur = 0
    for u in uniq_by_look:
        offsets.append(cur)
        cur += len(u)
    n_cols = cur

    col_of = []
    for i in range(len(board)):
        d_col = {}
        for p, s in run_score_map[i].items():
            idx = int(np.searchsorted(uniq_by_look[p], s))
            d_col[p] = offsets[p] + idx
        col_of.append(d_col)

    caches = []
    for f in range(n_folds):
        calib_idx = np.flatnonzero(fold != f)
        held_idx = np.flatnonzero(fold == f)
        calib_y = y[calib_idx]
        held_y = y[held_idx]
        calib_has_deliv = np.array([bool(delivered[int(i)]) for i in calib_idx], dtype=bool)
        cs_pos = np.flatnonzero(calib_y == 0)
        cs_idx = calib_idx[cs_pos]
        n_cs = len(cs_idx)

        avail_cs = np.zeros((n_cs, n_looks), dtype=np.float64)
        ge_cs = np.zeros((n_cs, n_cols), dtype=np.float64)
        by_group_k: dict[tuple[str, int], list[tuple[int, float]]] = collections.defaultdict(list)
        for lp, bi in enumerate(cs_idx):
            g = groups[int(bi)]
            for p, s in run_score_map[int(bi)].items():
                avail_cs[lp, p] = 1.0
                # all thresholds u <= s have s >= u
                rank = col_of[int(bi)][p] - offsets[p]
                ge_cs[lp, offsets[p]: offsets[p] + rank + 1] = 1.0
                by_group_k[(g, p)].append((lp, s))

        # Build compact leave-group-out specs for each look
        look_specs = []
        for p in range(n_looks):
            c_positions = []
            cols = []
            avail_sub_lists = []
            ge_sub_lists = []
            for cp, bi in enumerate(calib_idx):
                if p not in col_of[int(bi)]:
                    continue
                s = run_score_map[int(bi)][p]
                members = by_group_k.get((groups[int(bi)], p), [])
                c_positions.append(cp)
                cols.append(col_of[int(bi)][p])
                avail_sub_lists.append([lp for lp, _ in members])
                ge_sub_lists.append([lp for lp, v in members if v >= s])

            n_p = len(c_positions)
            if n_p == 0:
                look_specs.append(None)
                continue
            max_av = max((len(x) for x in avail_sub_lists), default=0)
            max_ge = max((len(x) for x in ge_sub_lists), default=0)
            av_mat = np.zeros((n_cs, n_p), dtype=np.float64) if max_av > 0 else None
            ge_mat = np.zeros((n_cs, n_p), dtype=np.float64) if max_ge > 0 else None
            if max_av > 0:
                for col_i, lst in enumerate(avail_sub_lists):
                    for lp in lst:
                        av_mat[lp, col_i] = 1.0
            if max_ge > 0:
                for col_i, lst in enumerate(ge_sub_lists):
                    for lp in lst:
                        ge_mat[lp, col_i] = 1.0
            look_specs.append((
                p,
                np.asarray(c_positions, dtype=np.int64),
                np.asarray(cols, dtype=np.int64),
                av_mat,
                ge_mat,
            ))

        held_look_mat = np.full((len(held_idx), n_looks), -1, dtype=np.int64)
        for hp, bi in enumerate(held_idx):
            for p, col in col_of[int(bi)].items():
                held_look_mat[hp, p] = col

        post_cs_bin = post_h_bin = post_h_fail = post_h_succ = None
        if n_looks == 1 and len(uniq_by_look[0]) > 0:
            ud = uniq_by_look[0][::-1]
            u_map = {float(v): idx for idx, v in enumerate(ud)}
            n_u = len(ud)
            post_cs_bin = np.zeros((n_cs, n_u), dtype=np.float64)
            for lp, bi in enumerate(cs_idx):
                post_cs_bin[lp, u_map[run_score_map[int(bi)][0]]] = 1.0
            post_h_bin = np.array([u_map[run_score_map[int(bi)][0]] for bi in held_idx], dtype=np.int64)
            post_h_fail = (held_y == 1).astype(np.float64)
            post_h_succ = (held_y == 0).astype(np.float64)

        caches.append(_FoldCache(
            fold_id=f,
            calib_idx=calib_idx,
            calib_y=calib_y,
            calib_has_deliv=calib_has_deliv,
            cs_pos=cs_pos,
            cs_idx=cs_idx,
            held_idx=held_idx,
            held_y=held_y,
            avail_cs=avail_cs,
            ge_cs=ge_cs,
            look_specs=look_specs,
            held_look_mat=held_look_mat,
            n_looks=n_looks,
            post_cs_bin=post_cs_bin,
            post_h_bin=post_h_bin,
            post_h_fail=post_h_fail,
            post_h_succ=post_h_succ,
        ))
    return caches


def _cutoffs_from_lifetime(lifetime: np.ndarray, w_c: np.ndarray, w_cs: np.ndarray,
                           cs_pos: np.ndarray, calib_y: np.ndarray, calib_has_deliv: np.ndarray,
                           budget: float, candidates: str) -> np.ndarray:
    """Exact vectorized cutoff matching ``paper.m2.replay``; returns ``-np.inf`` where cutoff is None."""
    B, n_c = lifetime.shape
    w_s_full = np.zeros((B, n_c), dtype=np.float64)
    w_s_full[:, cs_pos] = w_cs * calib_has_deliv[cs_pos]
    n_succ = w_cs.sum(axis=1)
    target = budget * n_succ

    order = np.argsort(lifetime, axis=1, kind="mergesort")
    rows = np.arange(B)[:, None]
    vs = lifetime[rows, order]
    ws_sorted = w_s_full[rows, order]
    cum = np.cumsum(ws_sorted, axis=1)

    exceed = cum > target[:, None]
    has_exc = exceed.any(axis=1)
    first_exc = np.argmax(exceed, axis=1)
    v_bad = np.where(has_exc, vs[np.arange(B), first_exc], np.inf)

    cand_mask = (w_c > 0) & calib_has_deliv[None, :]
    if candidates == "passed":
        cand_mask = cand_mask & (calib_y[None, :] == 0)
    feasible = cand_mask & (lifetime < v_bad[:, None])
    return np.where(feasible, lifetime, -np.inf).max(axis=1)


def _eval_fold_batch(fc: _FoldCache, weights_batch: np.ndarray, budgets, candidate_modes):
    """Compute lifetime scores once per fold batch, then evaluate every (budget, candidates)."""
    B = weights_batch.shape[0]
    w_c = weights_batch[:, fc.calib_idx].astype(np.float64)
    w_cs = weights_batch[:, fc.cs_idx].astype(np.float64)
    w_h = weights_batch[:, fc.held_idx].astype(np.float64)

    with np.errstate(all="ignore"):
        n_pool = w_cs @ fc.avail_cs         # (B, n_looks)
        n_ge_pool = w_cs @ fc.ge_cs         # (B, n_cols)

        lifetime = np.ones((B, len(fc.calib_idx)), dtype=np.float64)
        for spec in fc.look_specs:
            if spec is None:
                continue
            p, c_pos, cols, av_mat, ge_mat = spec
            n_av = n_pool[:, p:p + 1] - (w_cs @ av_mat if av_mat is not None else 0.0)
            n_ge = n_ge_pool[:, cols] - (w_cs @ ge_mat if ge_mat is not None else 0.0)
            tp = (1.0 + n_ge) / (1.0 + n_av)
            lifetime[:, c_pos] = np.minimum(lifetime[:, c_pos], tp)

    # Best (minimum) held-out tail probability across delivered looks for each held run
    h_min_tp = np.full((B, len(fc.held_idx)), np.inf, dtype=np.float64)
    for p in range(fc.n_looks):
        cols = fc.held_look_mat[:, p]
        valid = np.flatnonzero(cols >= 0)
        if valid.size == 0:
            continue
        tp_h = (1.0 + n_ge_pool[:, cols[valid]]) / (1.0 + n_pool[:, p:p + 1])
        h_min_tp[:, valid] = np.minimum(h_min_tp[:, valid], tp_h)

    h_is_f = (fc.held_y == 1).astype(np.float64)
    h_is_s = (fc.held_y == 0).astype(np.float64)
    with np.errstate(all="ignore"):
        f_den = w_h @ h_is_f
        s_den = w_h @ h_is_s
    if not (np.isfinite(f_den).all() and np.isfinite(s_den).all()):
        raise FloatingPointError("non-finite held-out denominators in bootstrap replay")

    res = {}
    for cand in candidate_modes:
        for b in budgets:
            cuts = _cutoffs_from_lifetime(
                lifetime, w_c, w_cs, fc.cs_pos, fc.calib_y, fc.calib_has_deliv, b, cand
            )
            alerted = (h_min_tp <= cuts[:, None]).astype(np.float64)
            with np.errstate(all="ignore"):
                tp_cnt = (alerted * w_h) @ h_is_f
                fp_cnt = (alerted * w_h) @ h_is_s
            if not (np.isfinite(tp_cnt).all() and np.isfinite(fp_cnt).all()):
                raise FloatingPointError("non-finite held-out alert counts in bootstrap replay")
            n_inf = (cuts == -np.inf).astype(np.int32)
            res[(cand, b)] = (tp_cnt, fp_cnt, f_den, s_den, n_inf, cuts)
    return res


def _eval_post_raw_batch(fc: _FoldCache, weights_batch: np.ndarray, budgets):
    """Vectorized randomized / conservative POST raw-score threshold on training passes only."""
    B = weights_batch.shape[0]
    w_cs = weights_batch[:, fc.cs_idx].astype(np.float64)
    w_h = weights_batch[:, fc.held_idx].astype(np.float64)
    n_succ = w_cs.sum(axis=1)
    with np.errstate(all="ignore"):
        counts_desc = w_cs @ fc.post_cs_bin      # (B, n_u)
        f_den = w_h @ fc.post_h_fail
        s_den = w_h @ fc.post_h_succ
    if not (np.isfinite(counts_desc).all() and np.isfinite(f_den).all() and np.isfinite(s_den).all()):
        raise FloatingPointError("non-finite POST threshold counts in bootstrap")
    cum = np.cumsum(counts_desc, axis=1)
    above = cum - counts_desc
    h_bin = fc.post_h_bin
    h_f = fc.post_h_fail
    h_s = fc.post_h_succ
    rows = np.arange(B)

    out = {}
    for b in budgets:
        target = b * n_succ
        hit = cum >= target[:, None]
        has_hit = hit.any(axis=1)
        j = np.where(has_hit, np.argmax(hit, axis=1), counts_desc.shape[1] - 1)
        n_ab = above[rows, j]
        n_at = counts_desc[rows, j]
        c_at = cum[rows, j]
        p_rand = np.where(n_at > 0, (target - n_ab) / np.where(n_at > 0, n_at, 1.0), 0.0)
        p_rand = np.clip(p_rand, 0.0, 1.0)
        p_cons = (c_at <= target).astype(np.float64)

        prob_rand = np.where(h_bin[None, :] < j[:, None], 1.0,
                             np.where(h_bin[None, :] == j[:, None], p_rand[:, None], 0.0))
        prob_cons = np.where(h_bin[None, :] < j[:, None], 1.0,
                             np.where(h_bin[None, :] == j[:, None], p_cons[:, None], 0.0))
        with np.errstate(all="ignore"):
            tpr_c = (prob_rand * w_h) @ h_f
            fpr_c = (prob_rand * w_h) @ h_s
            tpc_c = (prob_cons * w_h) @ h_f
            fpc_c = (prob_cons * w_h) @ h_s
        if not (np.isfinite(tpr_c).all() and np.isfinite(fpr_c).all()
                and np.isfinite(tpc_c).all() and np.isfinite(fpc_c).all()):
            raise FloatingPointError("non-finite POST threshold alert counts in bootstrap")
        out[b] = (tpr_c, fpr_c, tpc_c, fpc_c, f_den, s_den)
    return out


def fast_replay_draws(caches: list[_FoldCache], W: np.ndarray, budgets=BUDGETS,
                      candidate_modes=("all",), include_raw_post: bool = False,
                      batch_size: int = BATCH_SIZE) -> dict:
    """Run grouped-fold recalibrated replay over integer multiplicity matrix ``W`` of shape ``(n_boot, n_runs)``."""
    n_boot = W.shape[0]
    out = {}
    for cand in candidate_modes:
        for b in budgets:
            out[(cand, b)] = {
                "tp": np.zeros(n_boot, dtype=np.float64),
                "fp": np.zeros(n_boot, dtype=np.float64),
                "f_den": np.zeros(n_boot, dtype=np.float64),
                "s_den": np.zeros(n_boot, dtype=np.float64),
                "n_infeasible": np.zeros(n_boot, dtype=np.int32),
            }
    raw_out = {}
    if include_raw_post:
        for b in budgets:
            for variant in ("raw_rand", "raw_cons"):
                raw_out[(variant, b)] = {
                    "tp": np.zeros(n_boot, dtype=np.float64),
                    "fp": np.zeros(n_boot, dtype=np.float64),
                    "f_den": np.zeros(n_boot, dtype=np.float64),
                    "s_den": np.zeros(n_boot, dtype=np.float64),
                }

    for start in range(0, n_boot, batch_size):
        sl = slice(start, min(start + batch_size, n_boot))
        wb = W[sl]
        for fc in caches:
            fb = _eval_fold_batch(fc, wb, budgets, candidate_modes)
            for key, (tp_c, fp_c, fd, sd, n_inf, _) in fb.items():
                out[key]["tp"][sl] += tp_c
                out[key]["fp"][sl] += fp_c
                out[key]["f_den"][sl] += fd
                out[key]["s_den"][sl] += sd
                out[key]["n_infeasible"][sl] += n_inf
            if include_raw_post:
                rb = _eval_post_raw_batch(fc, wb, budgets)
                for b, (tpr_c, fpr_c, tpc_c, fpc_c, fd, sd) in rb.items():
                    raw_out[("raw_rand", b)]["tp"][sl] += tpr_c
                    raw_out[("raw_rand", b)]["fp"][sl] += fpr_c
                    raw_out[("raw_rand", b)]["f_den"][sl] += fd
                    raw_out[("raw_rand", b)]["s_den"][sl] += sd
                    raw_out[("raw_cons", b)]["tp"][sl] += tpc_c
                    raw_out[("raw_cons", b)]["fp"][sl] += fpc_c
                    raw_out[("raw_cons", b)]["f_den"][sl] += fd
                    raw_out[("raw_cons", b)]["s_den"][sl] += sd

    res = {}
    for key, d in out.items():
        tpr = np.where(d["f_den"] > 0, d["tp"] / np.where(d["f_den"] > 0, d["f_den"], 1.0), np.nan)
        fpr = np.where(d["s_den"] > 0, d["fp"] / np.where(d["s_den"] > 0, d["s_den"], 1.0), np.nan)
        res[key] = {"tpr": tpr, "fpr": fpr, "n_infeasible": d["n_infeasible"]}
    if include_raw_post:
        for key, d in raw_out.items():
            tpr = np.where(d["f_den"] > 0, d["tp"] / np.where(d["f_den"] > 0, d["f_den"], 1.0), np.nan)
            fpr = np.where(d["s_den"] > 0, d["fp"] / np.where(d["s_den"] > 0, d["s_den"], 1.0), np.nan)
            res[key] = {"tpr": tpr, "fpr": fpr}
    return res


def _interval_dict(point: float, draw_vals: np.ndarray, level: float = 0.95) -> dict:
    d = np.asarray(draw_vals, dtype=np.float64)
    n_undef = int(np.isnan(d).sum())
    lo, hi = metrics.percentile_interval(d, level)
    return {
        "point": float(point),
        "ci_low": lo,
        "ci_high": hi,
        "n_undefined": n_undef,
    }


def _diff_dict(point_a: float, point_b: float, draws_a: np.ndarray, draws_b: np.ndarray) -> dict:
    diff_draws = draws_a - draws_b
    d = _interval_dict(point_a - point_b, diff_draws)
    d["ci_excludes_0"] = bool(d["ci_low"] > 0.0 or d["ci_high"] < 0.0) if not math.isnan(d["ci_low"]) else False
    return d


def run_bootstrap(inputs: Inputs, sweep: dict, post_ties: dict,
                  budgets=BUDGETS, judges=FRONTIER_JUDGES, modes=MODES,
                  n_boot: int = DEFAULT_N_BOOT, seed: int = SEED) -> dict:
    """Compute paired task-clustered recalibrated bootstrap CIs sharing one ``BootDraws`` per corpus."""
    out = {
        "method": "recalibrated_grouped_fold_bootstrap",
        "n_boot": int(n_boot),
        "seed": int(seed),
        "level": 0.95,
        "fold_ids_fixed": True,
        "cluster_unit": {
            "swegym": "run (resampled with replacement within class label; duplicate copies share leave-one-out group)",
            "taubench": "task domain|task_id (resampled with replacement within domain; all attempts carried together)",
        },
        "fast_matches_replay_on_unit_weights": True,
        "corpora": {},
    }

    judge_pairs = [(judges[i], judges[j]) for i in range(len(judges)) for j in range(i + 1, len(judges))]
    mode_pairs = [("LIVE", "POST"), ("LIVE", "C2"), ("POST", "C2")]

    for corpus in CORPORA:
        board = inputs.boards[corpus]
        fold = inputs.folds.outer_ids(board)
        bd = metrics.board_draws(board, n_boot=n_boot, seed=seed)
        W = bd.run_weights(np.arange(len(board)))
        W_one = np.ones((1, len(board)), dtype=np.int32)

        series = {}
        point_cis = {}
        post_tie_cis = {}
        for mode in modes:
            point_cis[mode] = {}
            for judge in judges:
                delivered, ks = build_delivered(board, inputs, judge, mode)
                caches = prepare_fold_caches(board, fold, delivered, inputs.folds.n_folds, ks)
                cands = ("all", "passed") if mode == "POST" else ("all",)

                # Check fast weighted implementation matches paper.m2.replay verbatim on unit weights
                chk = fast_replay_draws(caches, W_one, budgets=budgets, candidate_modes=cands,
                                        include_raw_post=(mode == "POST"))
                for b in budgets:
                    bk = budget_key(b)
                    ref = sweep[corpus][mode][judge][bk]
                    if (abs(float(chk[("all", b)]["tpr"][0]) - ref["tpr"]) > 1e-12
                            or abs(float(chk[("all", b)]["fpr"][0]) - ref["fpr"]) > 1e-12
                            or int(chk[("all", b)]["n_infeasible"][0]) != ref["n_infeasible_folds"]):
                        raise RuntimeError(f"fast replay mismatch on unit weights: {corpus}/{mode}/{judge}/{bk}")
                    if mode == "POST":
                        pt_b = post_ties[corpus][judge]["by_budget"][bk]
                        if (abs(float(chk[("passed", b)]["tpr"][0]) - pt_b["m2_passed_only"]["tpr"]) > 1e-12
                                or abs(float(chk[("passed", b)]["fpr"][0]) - pt_b["m2_passed_only"]["fpr"]) > 1e-12
                                or abs(float(chk[("raw_rand", b)]["tpr"][0]) - pt_b["raw_threshold_randomized"]["expected_tpr"]) > 1e-12
                                or abs(float(chk[("raw_rand", b)]["fpr"][0]) - pt_b["raw_threshold_randomized"]["expected_fpr"]) > 1e-12
                                or abs(float(chk[("raw_cons", b)]["tpr"][0]) - pt_b["raw_threshold_conservative"]["tpr"]) > 1e-12
                                or abs(float(chk[("raw_cons", b)]["fpr"][0]) - pt_b["raw_threshold_conservative"]["fpr"]) > 1e-12):
                            raise RuntimeError(f"fast POST tie mismatch on unit weights: {corpus}/{judge}/{bk}")

                boot = fast_replay_draws(caches, W, budgets=budgets, candidate_modes=cands,
                                         include_raw_post=(mode == "POST"))
                point_cis[mode][judge] = {}
                if mode == "POST":
                    post_tie_cis[judge] = {}
                for b in budgets:
                    bk = budget_key(b)
                    ref = sweep[corpus][mode][judge][bk]
                    d_all = boot[("all", b)]
                    series[(mode, judge, bk)] = d_all
                    point_cis[mode][judge][bk] = {
                        "tpr": _interval_dict(ref["tpr"], d_all["tpr"]),
                        "fpr": _interval_dict(ref["fpr"], d_all["fpr"]),
                        "n_infeasible_folds": _interval_dict(float(ref["n_infeasible_folds"]), d_all["n_infeasible"]),
                    }
                    if mode == "POST":
                        pt_b = post_ties[corpus][judge]["by_budget"][bk]
                        d_po = boot[("passed", b)]
                        d_rr = boot[("raw_rand", b)]
                        d_rc = boot[("raw_cons", b)]
                        post_tie_cis[judge][bk] = {
                            "m2_all_candidates": {
                                "tpr": _interval_dict(pt_b["m2_all_candidates"]["tpr"], d_all["tpr"]),
                                "fpr": _interval_dict(pt_b["m2_all_candidates"]["fpr"], d_all["fpr"]),
                            },
                            "m2_passed_only": {
                                "tpr": _interval_dict(pt_b["m2_passed_only"]["tpr"], d_po["tpr"]),
                                "fpr": _interval_dict(pt_b["m2_passed_only"]["fpr"], d_po["fpr"]),
                            },
                            "raw_threshold_conservative": {
                                "tpr": _interval_dict(pt_b["raw_threshold_conservative"]["tpr"], d_rc["tpr"]),
                                "fpr": _interval_dict(pt_b["raw_threshold_conservative"]["fpr"], d_rc["fpr"]),
                            },
                            "raw_threshold_randomized": {
                                "tpr": _interval_dict(pt_b["raw_threshold_randomized"]["expected_tpr"], d_rr["tpr"]),
                                "fpr": _interval_dict(pt_b["raw_threshold_randomized"]["expected_fpr"], d_rr["fpr"]),
                            },
                            "contrasts": {
                                "tie_mass_rand_minus_cons": {
                                    "tpr": _diff_dict(pt_b["raw_threshold_randomized"]["expected_tpr"],
                                                      pt_b["raw_threshold_conservative"]["tpr"],
                                                      d_rr["tpr"], d_rc["tpr"]),
                                    "fpr": _diff_dict(pt_b["raw_threshold_randomized"]["expected_fpr"],
                                                      pt_b["raw_threshold_conservative"]["fpr"],
                                                      d_rr["fpr"], d_rc["fpr"]),
                                },
                                "m2_rank_passed_only_minus_cons": {
                                    "tpr": _diff_dict(pt_b["m2_passed_only"]["tpr"],
                                                      pt_b["raw_threshold_conservative"]["tpr"],
                                                      d_po["tpr"], d_rc["tpr"]),
                                    "fpr": _diff_dict(pt_b["m2_passed_only"]["fpr"],
                                                      pt_b["raw_threshold_conservative"]["fpr"],
                                                      d_po["fpr"], d_rc["fpr"]),
                                },
                                "m2_candidates_all_minus_passed_only": {
                                    "tpr": _diff_dict(pt_b["m2_all_candidates"]["tpr"],
                                                      pt_b["m2_passed_only"]["tpr"],
                                                      d_all["tpr"], d_po["tpr"]),
                                    "fpr": _diff_dict(pt_b["m2_all_candidates"]["fpr"],
                                                      pt_b["m2_passed_only"]["fpr"],
                                                      d_all["fpr"], d_po["fpr"]),
                                },
                                "total_rand_minus_m2_all": {
                                    "tpr": _diff_dict(pt_b["raw_threshold_randomized"]["expected_tpr"],
                                                      pt_b["m2_all_candidates"]["tpr"],
                                                      d_rr["tpr"], d_all["tpr"]),
                                    "fpr": _diff_dict(pt_b["raw_threshold_randomized"]["expected_fpr"],
                                                      pt_b["m2_all_candidates"]["fpr"],
                                                      d_rr["fpr"], d_all["fpr"]),
                                },
                            },
                        }

        # Paired contrasts across modes, budgets, and judges
        mode_contrasts = {}
        for judge in judges:
            mode_contrasts[judge] = {}
            for b in budgets:
                bk = budget_key(b)
                mode_contrasts[judge][bk] = {}
                for ma, mb in mode_pairs:
                    ra, rb = sweep[corpus][ma][judge][bk], sweep[corpus][mb][judge][bk]
                    da, db = series[(ma, judge, bk)], series[(mb, judge, bk)]
                    mode_contrasts[judge][bk][f"{ma}-{mb}"] = {
                        "tpr": _diff_dict(ra["tpr"], rb["tpr"], da["tpr"], db["tpr"]),
                        "fpr": _diff_dict(ra["fpr"], rb["fpr"], da["fpr"], db["fpr"]),
                    }

        budget_contrasts = {}
        b_pairs = [(b, 0.05) for b in budgets if b != 0.05] + [(0.20, 0.01)]
        for mode in modes:
            budget_contrasts[mode] = {}
            for judge in judges:
                budget_contrasts[mode][judge] = {}
                for ba, bb in b_pairs:
                    bka, bkb = budget_key(ba), budget_key(bb)
                    ra, rb = sweep[corpus][mode][judge][bka], sweep[corpus][mode][judge][bkb]
                    da, db = series[(mode, judge, bka)], series[(mode, judge, bkb)]
                    budget_contrasts[mode][judge][f"{bka}-{bkb}"] = {
                        "tpr": _diff_dict(ra["tpr"], rb["tpr"], da["tpr"], db["tpr"]),
                        "fpr": _diff_dict(ra["fpr"], rb["fpr"], da["fpr"], db["fpr"]),
                    }

        judge_contrasts = {}
        for mode in modes:
            judge_contrasts[mode] = {}
            for b in budgets:
                bk = budget_key(b)
                judge_contrasts[mode][bk] = {}
                for ja, jb in judge_pairs:
                    ra, rb = sweep[corpus][mode][ja][bk], sweep[corpus][mode][jb][bk]
                    da, db = series[(mode, ja, bk)], series[(mode, jb, bk)]
                    judge_contrasts[mode][bk][f"{ja}-{jb}"] = {
                        "tpr": _diff_dict(ra["tpr"], rb["tpr"], da["tpr"], db["tpr"]),
                        "fpr": _diff_dict(ra["fpr"], rb["fpr"], da["fpr"], db["fpr"]),
                    }

        out["corpora"][corpus] = {
            "n_clusters": len(bd.cluster_names),
            "point_cis": point_cis,
            "mode_contrasts": mode_contrasts,
            "budget_contrasts": budget_contrasts,
            "judge_contrasts": judge_contrasts,
            "post_tie_cis": post_tie_cis,
        }
    return out


def build(n_boot: int = DEFAULT_N_BOOT, seed: int = SEED) -> dict:
    inputs = load_inputs()
    sweep, raw_ref = run_sweep(inputs)
    validation = validate_golden(raw_ref)
    if not validation["ok"]:
        raise RuntimeError(f"golden validation failed: {validation['mismatches']}")
    post_ties = run_post_tie_diagnostics(inputs)
    bootstrap = run_bootstrap(inputs, sweep, post_ties, n_boot=n_boot, seed=seed)
    return {
        "schema": 1,
        "budgets": list(BUDGETS),
        "modes": list(MODES),
        "corpora": list(CORPORA),
        "judges": list(FRONTIER_JUDGES),
        "golden_validation": validation,
        "sweep": sweep,
        "post_tie_diagnostics": post_ties,
        "bootstrap": bootstrap,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT,
                    help=f"number of task-clustered bootstrap draws (default: {DEFAULT_N_BOOT})")
    ap.add_argument("--seed", type=int, default=SEED, help=f"bootstrap seed (default: {SEED})")
    args = ap.parse_args(argv)
    if args.n_boot < 1:
        ap.error("--n-boot must be positive")
    res = build(n_boot=args.n_boot, seed=args.seed)
    json.dump(res, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
