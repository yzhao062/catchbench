"""Unit a1b: follow-up checks on the request-only (C2) results for the three frontier judges.

Vendored from r3/a1b_analyses.py of the paper's experiment code (not released) for the standalone replay
(paper/replay.py). The computation (``group_rate_reader``, ``cross_fit_sign``, ``Ctx``, ``eval_point``,
``grid``, ``fixed_cohort``, ``checks``, rounding, and output layout) is the original's. Only the imports,
the file paths, and the data layer differ:

- boards, folds, and metrics come from ``paper.boards`` and ``paper.metrics``;
- C2 request token and character counts come from ``paper/data/c2_lengths.json`` (exported as scalars from
  the original frontier control manifests and request caches) via ``load_lengths``;
- ``r2_c2_scores.jsonl``, ``r2_scores.jsonl``, ``strict_structural.json``, ``r2_results.json``,
  ``r2_c2_results.json``, and ``a9_results.json`` are read from ``paper/data/``;
- ``cross_fit_sign`` computes the pooled AUC via ``metrics.within_fold_auc`` on a constant fold instead of
  ``metrics.pooled_auc`` so the replay requires ``numpy`` only;
- the fresh-run R3 reference for the reproduction checks is the R3 result the same replay has just
  regenerated (``saved_r3_paper``); the stored pre-Gemini R3 values the original also compared against
  (the five-judge run on the balanced board) are read from ``paper/data/historical_refs.json``;
- the markdown renderer and command line are not vendored; ``paper.replay`` writes the JSON.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np  # noqa: E402

from . import metrics  # noqa: E402
from . import run_r3  # noqa: E402
from .boards import STRICT_ACTIVE, load_boards, load_folds  # noqa: E402
from .run_r3 import DATA, JUDGES, KS, POST, POINTS, CONTROL_POINTS, load_answers, repo_of, auc_entry, diff_entry, rnd  # noqa: E402

FRONT = ("gpt62sol", "claudeopus55", "gemini4neon")  # gemini4neon added 2026-12-01
OPEN = ("gptoss120b", "mistral2506", "qwen35_27b")
CORPORA = ("swegym", "taubench")
LEN_VARIANTS = ("len_tok", "neg_len_tok", "cf_len_tok", "len_chr", "neg_len_chr", "cf_len_chr")
TOL4 = 1.1e-4     # stored r3 json is rounded to 4 decimals
TOL6 = 2e-6       # stored r2_c2 json is rounded to 6 decimals


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------

def group_rate_reader(y, fold, group):
    """R1 construction (g0/bridge/bridge.py _fit_oof_r1): for each held-out fold, the failure rate of the run's
    group among the runs of the other folds in the given population; the overall rate of those runs when the
    group is absent."""
    y = np.asarray(y)
    fold = np.asarray(fold)
    group = np.asarray([str(g) for g in group], dtype=object)
    out = np.empty(len(y), dtype=np.float64)
    for f in sorted(set(fold.tolist())):
        tr, te = fold != f, fold == f
        fallback = float(y[tr].mean())
        for g in sorted(set(group.tolist())):
            m_tr = tr & (group == g)
            out[te & (group == g)] = float(y[m_tr].mean()) if m_tr.any() else fallback
    return out


def cross_fit_sign(raw, y, fold):
    """raw * s_f for runs of outer fold f, s_f = +1 if the pooled AUC of raw on the board runs of the other
    folds is >= 0.5 and -1 otherwise (no label of the held-out fold is read)."""
    out = np.empty(len(raw), dtype=np.float64)
    signs = {}
    for f in sorted(set(fold.tolist())):
        tr = fold != f
        const_fold = np.zeros(int(tr.sum()), dtype=np.int64)
        s = 1.0 if metrics.within_fold_auc(y[tr], raw[tr], const_fold) >= 0.5 else -1.0
        out[fold == f] = s * raw[fold == f]
        signs[int(f)] = s
    return out, signs


class Ctx:
    """One corpus: board, shared draws, fold ids, labels and grouping arrays (board order)."""

    def __init__(self, corpus, board, folds):
        self.corpus, self.board = corpus, board
        self.draws = metrics.board_draws(board)
        self.fold = folds.outer_ids(board)
        self.y = board.labels()
        self.keys = board.key_strs()
        if corpus == "swegym":
            self.groupings = {"overall": None,
                              "within_repo": np.array([repo_of(k) for k in self.keys], dtype=object)}
        else:
            self.groupings = {"overall": None,
                              "within_agent_model": board.agent_models(),
                              "within_domain": np.array([r.domain for r in board.runs], dtype=object)}
        self.domain = np.array([r.domain for r in board.runs], dtype=object) if corpus == "taubench" else None
        self.repo = self.groupings.get("within_repo")

    def idx(self, p):
        return np.arange(len(self.board)) if p == POST else self.board.active(int(p))


def eval_point(ctx, idx, sc, diff_pairs, subsets=None):
    """AUCs of every reader in ``sc`` (arrays aligned with idx) and paired differences, under each grouping.
    ``subsets``: {name: boolean mask over idx}; each is evaluated alone (within-fold pairs of the subset)."""
    idx = np.asarray(idx)
    out = {"n_runs": int(len(idx)), "n_failed": int(ctx.y[idx].sum())}

    def one(sub_idx, sub_sc, group):
        pt = metrics.Point(sub_idx, ctx.y[sub_idx], ctx.fold[sub_idx], sub_sc, group=group)
        ent = {"n_runs": int(len(sub_idx)), "n_failed": int(ctx.y[sub_idx].sum()), "n_pairs": int(pt.pairs.n_pairs)}
        if pt.pairs.n_pairs == 0:
            return ent
        bt = metrics.bootstrap_point(ctx.draws, pt)
        ent["auc"] = {n: auc_entry(bt[n]) for n in sub_sc}
        ent["diffs"] = {f"{a}-{b}": diff_entry(metrics.difference(bt[a], bt[b])) for a, b in diff_pairs}
        return ent

    for gname, garr in ctx.groupings.items():
        out[gname] = one(idx, sc, None if garr is None else garr[idx])
    for sname, mask in (subsets or {}).items():
        mask = np.asarray(mask)
        out[sname] = one(idx[mask], {n: v[mask] for n, v in sc.items()}, None)
    return out


def close(a, b, tol):
    return abs(a - b) <= tol


def cmp_entry(mine, stored, tol, label, bad):
    for k in ("auc", "diff"):
        if k in stored:
            if not close(mine[k], stored[k], tol):
                bad.append(f"{label}.{k}: {mine[k]} vs {stored[k]}")
    for k in ("ci_low", "ci_high"):
        if not close(mine[k], stored[k], tol):
            bad.append(f"{label}.{k}: {mine[k]} vs {stored[k]}")


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------

def load_lengths(boards):
    """o200k_base token count and C2 text character length, per board run (from paper/data/c2_lengths.json)."""
    payload = json.loads((DATA / "c2_lengths.json").read_text(encoding="utf-8"))
    rows = {}
    for corpus, run_key, tok, chars in payload["rows"]:
        key = (corpus, run_key)
        assert key not in rows
        rows[key] = (tok, chars)
    assert len(rows) == sum(len(bd) for bd in boards.values()), "C2 length rows != board runs"
    out = {}
    for corpus, board in boards.items():
        tok, chars = [], []
        for run in board.runs:
            t, c = rows[(corpus, run.key_str)]
            tok.append(t)
            chars.append(c)
        out[corpus] = (np.array(tok, dtype=float), np.array(chars, dtype=float))
    return out


def build(saved_r3_paper: dict) -> dict:
    """The a1b result (rounded to 4 decimals). ``saved_r3_paper`` is the R3 result of ``run_r3.build``,
    rounded and read back from its JSON."""
    boards, folds = load_boards(), load_folds()
    ctxs = {c: Ctx(c, boards[c], folds) for c in CORPORA}
    lengths = load_lengths(boards)

    # answers
    names = FRONT + OPEN
    full = {n: load_answers(JUDGES[n], "full")[0] for n in names}
    c2 = {n: load_answers(JUDGES[n], "C2")[0] for n in names}
    c2_status = {n: load_answers(JUDGES[n], "C2")[1] for n in FRONT}
    for corpus in CORPORA:
        ctx = ctxs[corpus]
        for n in names:
            miss_c2 = [k for k in ctx.keys if (corpus, None, k) not in c2[n]]
            assert not miss_c2, f"{n} C2 rows missing for {corpus}: {len(miss_c2)}"
            for p in POINTS:
                miss = [ctx.keys[i] for i in ctx.idx(p) if (corpus, p, ctx.keys[i]) not in full[n]]
                assert not miss, f"{n} full rows missing for {corpus} {p}: {len(miss)}"
    invalid = {n: {corpus: sum(1 for (cp, k, key), s in c2_status[n].items() if cp == corpus and s == "invalid_50")
                   for corpus in CORPORA} for n in FRONT}

    # R2 text readers (full view and C2-only)
    r2_full = {}
    for line in open(DATA / "r2_scores.jsonl", encoding="utf-8"):
        r = json.loads(line)
        r2_full[(r["corpus"], r["k"], r["run_key"])] = float(r["r2b"])
    r2c2 = {}
    for line in open(DATA / "r2_c2_scores.jsonl", encoding="utf-8"):
        r = json.loads(line)
        r2c2[(r["corpus"], r["run_key"])] = float(r["r2b_c2"])

    # static per-run readers (board order)
    static = {}
    signs = {}
    for corpus in CORPORA:
        ctx = ctxs[corpus]
        tok, chars = lengths[corpus]
        st = {"len_tok": tok, "neg_len_tok": -tok, "len_chr": chars, "neg_len_chr": -chars}
        st["cf_len_tok"], s1 = cross_fit_sign(tok, ctx.y, ctx.fold)
        st["cf_len_chr"], s2 = cross_fit_sign(chars, ctx.y, ctx.fold)
        signs[corpus] = {"tokens": s1, "chars": s2}
        for n in names:
            st[f"{n}:C2"] = np.array([c2[n][(corpus, None, k)] for k in ctx.keys], dtype=float)
        st["R2b_C2"] = np.array([r2c2[(corpus, k)] for k in ctx.keys], dtype=float)
        if corpus == "taubench":
            st["Domain"] = group_rate_reader(ctx.y, ctx.fold, ctx.domain)
            st["Agent"] = group_rate_reader(ctx.y, ctx.fold, ctx.board.agent_models())
        static[corpus] = st

    def point_scores(corpus, p, idx, judges, extra=True):
        ctx, st = ctxs[corpus], static[corpus]
        sc = {}
        for n in judges:
            sc[f"{n}:full"] = np.array([full[n][(corpus, p, ctx.keys[i])] for i in idx], dtype=float)
            sc[f"{n}:C2"] = st[f"{n}:C2"][idx]
        if extra:
            for n in LEN_VARIANTS + ("R2b_C2",):
                sc[n] = st[n][idx]
            sc["R2b"] = np.array([r2_full[(corpus, p, ctx.keys[i])] for i in idx], dtype=float)
            if corpus == "taubench":
                y, f = ctx.y[idx], ctx.fold[idx]
                sc["Domain"] = st["Domain"][idx]
                sc["Domain_act"] = group_rate_reader(y, f, ctx.domain[idx])
                sc["Agent"] = st["Agent"][idx]
        return sc

    # ------------------------------------------------------------------------------------------
    # main grid: items 1, 2, 4 (all readers at every point on the runs active there)
    # ------------------------------------------------------------------------------------------
    grid = {c: {} for c in CORPORA}
    for corpus in CORPORA:
        ctx = ctxs[corpus]
        for p in POINTS:
            idx = ctx.idx(p)
            sc = point_scores(corpus, p, idx, FRONT)
            diffs = []
            for j in FRONT:
                diffs.append((f"{j}:full", f"{j}:C2"))
                diffs += [(f"{j}:C2", v) for v in LEN_VARIANTS]
                if corpus == "taubench":
                    diffs += [(f"{j}:C2", "Domain"), (f"{j}:C2", "R2b_C2")]
            if corpus == "taubench":
                diffs += [("R2b_C2", "Domain"), ("R2b_C2", "Domain_act"), ("R2b_C2", "Agent")]
            subsets = None
            if corpus == "taubench":
                dom = ctx.domain[idx]
                subsets = {f"domain={d}": dom == d for d in ("airline", "retail")}
            grid[corpus][str(p)] = eval_point(ctx, idx, sc, diffs, subsets)

    # ------------------------------------------------------------------------------------------
    # item 3: fixed cohort (active at k = 32)
    # ------------------------------------------------------------------------------------------
    fixed = {c: {} for c in CORPORA}
    cohort = {}
    for corpus in CORPORA:
        ctx = ctxs[corpus]
        idx = ctx.board.active(32)
        cohort[corpus] = {"n_runs": int(len(idx)), "n_failed": int(ctx.y[idx].sum()),
                          "n_passed": int((1 - ctx.y[idx]).sum())}
        for p in [k for k in KS] + [POST]:
            sc = point_scores(corpus, p, idx, FRONT, extra=False)
            diffs = [(f"{j}:full", f"{j}:C2") for j in FRONT]
            fixed[corpus][str(p)] = eval_point(ctx, idx, sc, diffs)
    assert all(cohort[c]["n_runs"] == STRICT_ACTIVE[c][32] for c in CORPORA)

    # ------------------------------------------------------------------------------------------
    # reproduction checks
    # ------------------------------------------------------------------------------------------
    checks = {}
    stored = saved_r3_paper
    # the stored pre-Gemini r3 values the original compared against, shipped as paper/data/historical_refs.json
    stored_old = json.loads((DATA / "historical_refs.json").read_text(encoding="utf-8"))["pre_gemini_r3"]
    # (a) full-view AUC of the frontier judges at every point, overall and within, vs the stored pre-Gemini r3
    bad, n_cells = [], 0
    wkey = {"swegym": "within_repo", "taubench": "within_agent_model"}
    for corpus in CORPORA:
        for p in POINTS:
            g = grid[corpus][str(p)]
            for j in FRONT:
                ref = stored if j == "gemini4neon" else stored_old  # gemini: fresh run only
                cmp_entry(g["overall"]["auc"][f"{j}:full"], ref[corpus]["points"][str(p)]["auc"][j],
                          TOL4, f"{corpus}/{p}/{j}", bad)
                cmp_entry(g[wkey[corpus]]["auc"][f"{j}:full"], ref[corpus]["points"][str(p)][
                          {"swegym": "within_repo", "taubench": "within_agent_model"}[corpus]]["auc"][j],
                          TOL4, f"{corpus}/{p}/{j}/within", bad)
                n_cells += 2
    checks["full_auc_vs_stored_r3"] = {"cells": n_cells, "mismatches": bad}
    assert not bad, bad[:5]

    # (b) controls (full, C2, full-C2; overall and within) for all six judges vs the regenerated r3 json
    bad, n_cells = [], 0
    for corpus in CORPORA:
        ctx = ctxs[corpus]
        for p in CONTROL_POINTS:
            idx = ctx.idx(p)
            sc = point_scores(corpus, p, idx, FRONT + OPEN, extra=False)
            diffs = [(f"{j}:full", f"{j}:C2") for j in FRONT + OPEN]
            mine = eval_point(ctx, idx, sc, diffs)
            for j in FRONT + OPEN:
                ref = stored[corpus]["controls"][j][str(p)]
                for gname, rkey in (("overall", None), (wkey[corpus], wkey[corpus])):
                    r = ref if rkey is None else ref[rkey]
                    m = mine[gname]
                    for v in ("full", "C2"):
                        cmp_entry(m["auc"][f"{j}:{v}"], r["auc"][v], TOL4, f"{corpus}/{p}/{j}/{gname}/{v}", bad)
                    cmp_entry(m["diffs"][f"{j}:full-{j}:C2"], r["diffs"]["full-C2"], TOL4,
                              f"{corpus}/{p}/{j}/{gname}/full-C2", bad)
                    n_cells += 3
    checks["controls_vs_fresh_run_r3_five_judges"] = {"cells": n_cells, "mismatches": bad}
    assert not bad, bad[:5]
    bad, n_cells = [], 0
    for corpus in CORPORA:
        for j in OPEN:
            for p in CONTROL_POINTS:
                a, b = stored[corpus]["controls"][j][str(p)], stored_old[corpus]["controls"][j][str(p)]
                n_cells += 1
                if a != b:
                    bad.append(f"{corpus}/{j}/{p}")
    checks["fresh_run_r3_open_controls_equal_stored_json"] = {"cells": n_cells, "mismatches": bad}
    assert not bad

    # (c) R1 construction vs paper/data/strict_structural.json (tau-bench agent-model reader, active partitions)
    struct = json.loads((DATA / "strict_structural.json").read_text(encoding="utf-8"))
    ctx = ctxs["taubench"]
    bad, n_cells = [], 0
    for p in POINTS:
        idx = ctx.idx(p)
        r1 = group_rate_reader(ctx.y[idx], ctx.fold[idx], ctx.board.agent_models()[idx])
        oof = np.asarray(struct["corpora"]["taubench"]["points"][str(p)]["oof"]["scores"]["R1"], dtype=float)
        if not np.allclose(r1, oof, atol=1e-12, rtol=0):
            bad.append(f"R1 scores differ at {p}")
        for gname, grp in (("within_fold", None), ("within_agent_model", ctx.board.agent_models()[idx])):
            pt = metrics.Point(idx, ctx.y[idx], ctx.fold[idx], {"R1": r1}, group=grp)
            bt = metrics.bootstrap_point(ctx.draws, pt)["R1"]
            ref = struct["corpora"]["taubench"]["points"][str(p)][gname]["R1"]
            lo, hi = bt.interval()
            for a, b, lab in ((bt.point, ref["auc"], "auc"), (lo, ref["ci_low"], "lo"), (hi, ref["ci_high"], "hi")):
                n_cells += 1
                if not close(a, b, 1e-9):
                    bad.append(f"R1 {gname} {p} {lab}: {a} vs {b}")
    checks["R1_construction_vs_strict_structural"] = {"cells": n_cells, "mismatches": bad}
    assert not bad, bad[:5]

    # (d) R2b and R2b_C2 vs stored r2_results.json and r2_c2_results.json
    r2s = json.loads((DATA / "r2_results.json").read_text(encoding="utf-8"))["results"]
    r2c = json.loads((DATA / "r2_c2_results.json").read_text(encoding="utf-8"))["results"]
    bad, n_cells = [], 0
    for corpus in CORPORA:
        for p in POINTS:
            g = grid[corpus][str(p)]["overall"]["auc"]
            cmp_entry(g["R2b"], r2s[corpus]["points"][str(p)]["auc"]["R2b"], TOL6, f"R2b/{corpus}/{p}", bad)
            cmp_entry(g["R2b_C2"], r2c[corpus]["points"][str(p)]["auc"]["R2b_C2"], TOL6, f"R2b_C2/{corpus}/{p}", bad)
            n_cells += 2
            wk = wkey[corpus]
            gw = grid[corpus][str(p)][wk]["auc"]
            cmp_entry(gw["R2b_C2"], r2c[corpus]["points"][str(p)][wk]["auc"]["R2b_C2"], TOL6, f"R2b_C2/{corpus}/{p}/w", bad)
            n_cells += 1
    checks["R2b_and_R2b_C2_vs_stored"] = {"cells": n_cells, "mismatches": bad}
    assert not bad, bad[:5]

    # (e) fixed-cohort full-view AUCs of the frontier judges vs unit a9 (same cohort definition)
    a9 = json.loads((DATA / "a9_results.json").read_text(encoding="utf-8"))["fixed_cohort"]
    bad, n_cells = [], 0
    for corpus in CORPORA:
        assert a9[corpus]["k_max"] == 32 and a9[corpus]["fixed_n_runs"] == cohort[corpus]["n_runs"]
        for p in [k for k in KS] + [POST]:
            for j in FRONT:
                cmp_entry(fixed[corpus][str(p)]["overall"]["auc"][f"{j}:full"],
                          a9[corpus]["fixed_cohort"][str(p)]["auc"][j], 1e-4, f"a9/{corpus}/{p}/{j}", bad)
                n_cells += 1
    checks["fixed_cohort_full_auc_vs_a9"] = {"cells": n_cells, "mismatches": bad}
    assert not bad, bad[:5]

    res = {"seed": ctxs["swegym"].draws.seed, "n_boot": ctxs["swegym"].draws.n_boot, "grid": grid,
           "fixed_cohort": fixed, "cohort": cohort, "checks": checks, "cf_signs": signs,
           "c2_invalid_50": invalid,
           "length_summary": {c: {"tok_min": float(lengths[c][0].min()), "tok_max": float(lengths[c][0].max()),
                                  "chr_min": float(lengths[c][1].min()), "chr_max": float(lengths[c][1].max())}
                              for c in CORPORA}}
    return rnd(res, 4)
