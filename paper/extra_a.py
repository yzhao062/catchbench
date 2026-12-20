"""extra_numbers, item (a): each judge minus R-repo (SWE-Gym) and minus R2b and R5 (tau-bench).

Vendored from r3/extra_numbers.py item (a) of the paper's experiment code (not released) for the
standalone replay (paper/replay.py). Only what item (a) needs is kept, and the computation (``rnd``,
``sign_of``, ``auc_entry``, ``diff_entry``, ``Ctx.scores_at``, and ``run_a``) is the original's. Only the
imports, the file paths, and the data layer differ:

- boards, folds, and metrics come from ``paper.boards`` and ``paper.metrics``;
- judge answers, ``repo_reader``, and ``DATA`` come from ``paper.run_r3`` and ``paper/data/``;
- ``Ctx`` loads the subset of the original's inputs that item (a) reads (boards, folds,
  ``strict_structural.json``, ``r2_scores.jsonl``, ``r5_scores.jsonl``, judge answers, and ``R-repo``);
- the crosscheck against the stored R3 result takes that result from the replay's own R3 run
  (``stored_r3``) instead of from a file;
- items (b), (c), and (d), the markdown renderer, the self-tests, and the command line are not vendored;
  ``paper.replay`` writes the JSON via ``slice_a``.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np  # noqa: E402

from . import metrics  # noqa: E402
from .boards import load_boards, load_folds  # noqa: E402
from .run_r3 import DATA, JUDGES, load_answers, repo_reader  # noqa: E402

KS = (4, 6, 8, 12, 16, 24, 32)
POST = "post"
POINTS = KS + (POST,)
CORPORA = ("swegym", "taubench")
JUDGE_NAMES = ("gpt62sol", "claudeopus55", "gemini4neon", "gptoss120b", "mistral2506", "qwen35_27b")
BASE = ("R0", "R-dep", "R2a", "R2b")
TOL = 1.1e-4          # stored results are rounded to 4 decimals; allow one unit in the last place

SLICE_NOTE = ("Slice of experiments/catchbench-impact/results/balanced/r3/extra_numbers.json (repository-balanced "
              "SWE-Gym board): item a (judge minus R-repo on SWE-Gym, judge minus R2b and R5 on tau-bench).")


def rnd(o, nd=4):
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, dict):
        return {k: rnd(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v, nd) for v in o]
    return o


def sign_of(lo: float, hi: float) -> str:
    """'+' when the whole interval is above 0, '-' when it is below, '0' when it contains 0."""
    if lo > 0:
        return "+"
    if hi < 0:
        return "-"
    return "0"


def auc_entry(pb):
    lo, hi = pb.interval()
    return {"auc": pb.point, "ci_low": lo, "ci_high": hi, "n_undefined": pb.n_undefined}


def diff_entry(d):
    lo, hi = d.interval()
    return {"diff": d.point, "ci_low": lo, "ci_high": hi, "n_undefined": d.n_undefined,
            "ci_excludes_0": bool(lo > 0 or hi < 0), "sign": sign_of(lo, hi)}


# --------------------------------------------------------------------------------------------
# Shared inputs
# --------------------------------------------------------------------------------------------

class Ctx:
    """Boards, folds, stored reader scores, and judge answers, loaded once (read-only): the part of the
    original's ``Ctx`` that item (a) reads."""

    def __init__(self):
        self.metrics = metrics
        self.boards, self.folds = load_boards(), load_folds()
        self.struct = json.loads((DATA / "strict_structural.json").read_text(encoding="utf-8"))
        self.r2 = {}
        for line in open(DATA / "r2_scores.jsonl", encoding="utf-8"):
            r = json.loads(line)
            self.r2[(r["corpus"], r["k"], r["run_key"])] = r
        self.r5 = {}
        for line in open(DATA / "r5_scores.jsonl", encoding="utf-8"):
            r = json.loads(line)
            self.r5[(r["corpus"], r["k"], r["run_key"])] = r["r5"]
        self.judges = [n for n in JUDGE_NAMES if JUDGES[n].exists()]
        assert len(self.judges) == len(JUDGE_NAMES), self.judges
        self.answers = {n: load_answers(JUDGES[n])[0] for n in self.judges}
        self.fold = {c: self.folds.outer_ids(self.boards[c]) for c in CORPORA}
        self.y = {c: self.boards[c].labels() for c in CORPORA}
        self.draws = {c: metrics.board_draws(self.boards[c]) for c in CORPORA}
        rs, repos = repo_reader(self.boards["swegym"], self.fold["swegym"])
        self.repo_score, self.repos = rs, repos
        self.models = self.boards["taubench"].agent_models()

    def scores_at(self, corpus: str, k):
        """Board indices, run keys, and the score of every reader that covers every survivor at point k
        (the assembly of run_r3.build, lines 156-182)."""
        oof = self.struct["corpora"][corpus]["points"][str(k)]["oof"]
        idx = np.asarray(oof["run_idx"], dtype=np.int64)
        keys = list(oof["keys"])
        assert keys == [self.boards[corpus].runs[i].key_str for i in idx]
        sc = {"R0": np.asarray(oof["scores"]["R0"], dtype=float),
              "R-dep": np.asarray(oof["scores"]["R-dep"], dtype=float),
              "R2a": np.array([self.r2[(corpus, k, key)]["r2a"] for key in keys], dtype=float),
              "R2b": np.array([self.r2[(corpus, k, key)]["r2b"] for key in keys], dtype=float)}
        if corpus == "swegym":
            sc["R-repo"] = self.repo_score[idx]
        got = [self.r5.get((corpus, k, key)) for key in keys]
        if all(g is not None for g in got):
            sc["R5"] = np.array(got, dtype=float)
        for name in self.judges:
            got = [self.answers[name].get((corpus, k, key)) for key in keys]
            if all(g is not None for g in got):
                sc[name] = np.array(got, dtype=float)
        return idx, keys, sc


# --------------------------------------------------------------------------------------------
# Item (a): judge minus R-repo (SWE-Gym), judge minus R2b and R5 (tau-bench)
# --------------------------------------------------------------------------------------------

def run_a(ctx: Ctx, stored_r3: dict) -> tuple[dict, dict]:
    m = ctx.metrics
    stored = stored_r3
    res = {}
    cmp = {"cells": 0, "max_abs_dev": 0.0, "mismatches": []}

    def check(label, mine, theirs):
        dev = abs(round(float(mine), 4) - float(theirs))
        cmp["cells"] += 1
        cmp["max_abs_dev"] = max(cmp["max_abs_dev"], dev)
        if dev > TOL:
            cmp["mismatches"].append({"cell": label, "mine": float(mine), "stored": float(theirs)})

    for corpus in CORPORA:
        draws = ctx.draws[corpus]
        y, fold = ctx.y[corpus], ctx.fold[corpus]
        out = {"points": {}}
        for k in POINTS:
            idx, keys, sc = ctx.scores_at(corpus, k)
            readers = list(sc)
            point = m.Point(idx, y[idx], fold[idx], sc)
            boot = m.bootstrap_point(draws, point)
            ent = {"n_runs": int(len(idx)), "n_failed": int(y[idx].sum()),
                   "n_within_fold_pairs": point.pairs.n_pairs,
                   "auc": {n: auc_entry(boot[n]) for n in readers}, "diffs": {}}
            st = stored[corpus]["points"][str(k)]
            for n in readers:                       # AUCs against the stored run_r3 output
                if n in st["auc"]:
                    for f_, key in (("auc", "auc"), ("ci_low", "ci_low"), ("ci_high", "ci_high")):
                        check(f"{corpus}/{k}/auc/{n}/{f_}", ent["auc"][n][f_], st["auc"][n][key])
            for j in ctx.judges:                    # judge minus the four base readers (stored in run_r3)
                for b in BASE:
                    e = diff_entry(m.difference(boot[j], boot[b]))
                    ent["diffs"][f"{j}-{b}"] = e
                    for f_, key in (("diff", "diff"), ("ci_low", "ci_low"), ("ci_high", "ci_high")):
                        check(f"{corpus}/{k}/diff/{j}-{b}/{f_}", e[f_], st["diffs"][f"{j}-{b}"][key])
            if corpus == "swegym":                  # NEW: judge minus R-repo
                for j in ctx.judges:
                    ent["diffs"][f"{j}-R-repo"] = diff_entry(m.difference(boot[j], boot["R-repo"]))
                pr = m.Point(idx, y[idx], fold[idx], sc, group=ctx.repos[idx])
                br = m.bootstrap_point(draws, pr)
                ent["within_repo"] = {"n_pairs": pr.pairs.n_pairs, "diffs": {}}
                sw = st["within_repo"]["diffs"]
                for j in ctx.judges:
                    for b in BASE:
                        e = diff_entry(m.difference(br[j], br[b]))
                        ent["within_repo"]["diffs"][f"{j}-{b}"] = e
                        for f_ in ("diff", "ci_low", "ci_high"):
                            check(f"{corpus}/{k}/within_repo/{j}-{b}/{f_}", e[f_], sw[f"{j}-{b}"][f_])
            else:                                   # tau-bench: NEW judge minus R5 (R2b is already in BASE)
                if "R5" in sc:
                    for j in ctx.judges:
                        ent["diffs"][f"{j}-R5"] = diff_entry(m.difference(boot[j], boot["R5"]))
                pg = m.Point(idx, y[idx], fold[idx], sc, group=ctx.models[idx])
                bg = m.bootstrap_point(draws, pg)
                ent["within_agent_model"] = {"n_pairs": pg.pairs.n_pairs, "diffs": {}}
                sw = st["within_agent_model"]["diffs"]
                for j in ctx.judges:
                    for b in BASE:
                        e = diff_entry(m.difference(bg[j], bg[b]))
                        ent["within_agent_model"]["diffs"][f"{j}-{b}"] = e
                        for f_ in ("diff", "ci_low", "ci_high"):
                            check(f"{corpus}/{k}/within_agent_model/{j}-{b}/{f_}", e[f_], sw[f"{j}-{b}"][f_])
                    if "R5" in sc:
                        ent["within_agent_model"]["diffs"][f"{j}-R5"] = diff_entry(
                            m.difference(bg[j], bg["R5"]))
            out["points"][str(k)] = ent
        res[corpus] = out

    # headline: judge minus R-repo on SWE-Gym
    cells = []
    for k in POINTS:
        for j in ctx.judges:
            e = res["swegym"]["points"][str(k)]["diffs"][f"{j}-R-repo"]
            cells.append((k, j, e))
    lo_cell = min(cells, key=lambda c: c[2]["diff"])
    hi_cell = max(cells, key=lambda c: c[2]["diff"])

    def tally(sel):
        t = {"+": 0, "-": 0, "0": 0}
        for k, j, e in cells:
            if sel(k):
                t[e["sign"]] += 1
        return t

    res["swegym"]["headline_judge_minus_Rrepo"] = {
        "smallest": {"point": str(lo_cell[0]), "judge": lo_cell[1], **{k_: v for k_, v in lo_cell[2].items()
                                                                       if k_ in ("diff", "ci_low", "ci_high")}},
        "largest": {"point": str(hi_cell[0]), "judge": hi_cell[1], **{k_: v for k_, v in hi_cell[2].items()
                                                                      if k_ in ("diff", "ci_low", "ci_high")}},
        "n_cells": len(cells),
        "prefix_cells": {"n": len(KS) * len(ctx.judges), "interval_above_0": tally(lambda k: k != POST)["+"],
                         "interval_below_0": tally(lambda k: k != POST)["-"],
                         "interval_contains_0": tally(lambda k: k != POST)["0"]},
        "post_cells": {"n": len(ctx.judges), "interval_above_0": tally(lambda k: k == POST)["+"],
                       "interval_below_0": tally(lambda k: k == POST)["-"],
                       "interval_contains_0": tally(lambda k: k == POST)["0"]},
    }
    cmp["max_abs_dev"] = float(cmp["max_abs_dev"])
    return res, cmp


def slice_a(a: dict) -> dict:
    """Item a in the same format as ``extra_d.slice_d``: rounded to ten decimals, with ``_note`` and ``a``."""
    stored = json.loads(json.dumps(rnd({"a": a}, 10), indent=1))
    return {"_note": SLICE_NOTE, "a": stored["a"]}
