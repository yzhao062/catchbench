"""extra_numbers, item (d): first alert at the 5% budget, decisions remaining as a fraction of the run's length.

Vendored from experiments/catchbench-impact/r3/extra_numbers.py for the standalone replay; only what item d
needs. ``rnd``, ``remaining_fractions``, ``summarize_fractions``, and ``run_d`` are the original's; ``Ctx``
loads the subset of the original's inputs that item d reads (boards, folds, the stored reader scores, the
judge answers, R-repo); and the original's crosscheck against the stored M2 result takes that result from
the replay's own M2 run (``stored_m2``) instead of from a file. Imports and paths differ; the arithmetic does not.

(d) First alert at the 5% budget (r3/m2.py replay): decisions remaining at the alert as a fraction of the run's
    length, for every judge, each frontier judge's request-only view, R2a, R0, R2b and R-repo.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections
import json
import statistics

import numpy as np

from . import m2
from .run_r3 import DATA, JUDGES, load_answers, repo_reader

KS = (4, 6, 8, 12, 16, 24, 32)
POST = "post"
POINTS = KS + (POST,)
CORPORA = ("swegym", "taubench")
JUDGE_NAMES = ("gpt62sol", "claudeopus55", "gemini4neon", "gptoss120b", "mistral2506", "qwen35_27b")
FRONTIER = ("gpt62sol", "claudeopus55", "gemini4neon")
C_SEED = 20261128     # e1c/ca/step1_vs_board.py
C_DRAWS = 10_000

# The note the figure-source slice carries (the original's slice of item d is written by figure-src tooling).
SLICE_NOTE = ("Slice of experiments/catchbench-impact/results/balanced/r3/extra_numbers.json (repository-balanced "
              "SWE-Gym board): item d (first alert, median fraction of the run still ahead).")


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



def remaining_fractions(n_steps, alert_k):
    """(n_steps - k) / n_steps for each run with an alert (alert_k not None): the decisions remaining at the
    alert, counting the pending decision, as a fraction of the run's length."""
    return [(n - k) / n for n, k in zip(n_steps, alert_k) if k is not None]


def summarize_fractions(fr, n_boot=2000, seed=C_SEED):
    """Median and mean of the fractions with a run-level percentile interval (resampling the alerted runs)."""
    if not fr:
        return {"n": 0, "median": None, "mean": None, "median_ci": [None, None], "mean_ci": [None, None]}
    a = np.asarray(fr, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    med = np.median(a[idx], axis=1)
    mean = a[idx].mean(axis=1)
    return {"n": int(len(a)), "median": float(np.median(a)), "mean": float(a.mean()),
            "median_ci": [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))],
            "mean_ci": [float(np.percentile(mean, 2.5)), float(np.percentile(mean, 97.5))]}


# --------------------------------------------------------------------------------------------
# Shared inputs
# --------------------------------------------------------------------------------------------

class Ctx:
    """Boards, folds, stored reader scores, and judge answers, loaded once (read-only): the part of the
    original's ``Ctx`` that item d reads."""

    def __init__(self):
        from .boards import load_boards, load_folds

        self.boards, self.folds = load_boards(), load_folds()
        self.struct = json.loads((DATA / "strict_structural.json").read_text())
        self.r2 = {}
        for line in open(DATA / "r2_scores.jsonl", encoding="utf-8"):
            r = json.loads(line)
            self.r2[(r["corpus"], r["k"], r["run_key"])] = r
        self.judges = [n for n in JUDGE_NAMES if JUDGES[n].exists()]
        assert len(self.judges) == len(JUDGE_NAMES), self.judges
        self.answers = {n: load_answers(JUDGES[n])[0] for n in self.judges}
        self.request = {n: load_answers(JUDGES[n], "C2")[0] for n in self.judges if n in FRONTIER}
        self.fold = {c: self.folds.outer_ids(self.boards[c]) for c in CORPORA}
        rs, repos = repo_reader(self.boards["swegym"], self.fold["swegym"])
        self.repo_score, self.repos = rs, repos


# --------------------------------------------------------------------------------------------
# Item (d): first alert, decisions remaining as a fraction of the run's length
# --------------------------------------------------------------------------------------------

def run_d(ctx: Ctx, stored_m2: dict) -> tuple[dict, dict]:
    stored = stored_m2
    res, cmp = {}, {"cells": 0, "mismatches": []}
    for corpus in CORPORA:
        board, fold = ctx.boards[corpus], ctx.fold[corpus]
        y = [r.label for r in board.runs]
        steps = [r.n_steps for r in board.runs]
        sources = {j: ctx.answers[j] for j in ctx.judges}
        sources["R2a"] = {(c, k, key): float(v["r2a"]) for (c, k, key), v in ctx.r2.items() if k != POST}
        sources["R2b"] = {(c, k, key): float(v["r2b"]) for (c, k, key), v in ctx.r2.items() if k != POST}
        r0 = {}
        for k in KS:
            oof = ctx.struct["corpora"][corpus]["points"][str(k)]["oof"]
            for key, s in zip(oof["keys"], oof["scores"]["R0"]):
                r0[(corpus, k, key)] = float(s)
        sources["R0"] = r0
        if corpus == "swegym":
            sources["R-repo"] = {(corpus, k, r.key_str): float(ctx.repo_score[i]) for i, r in enumerate(board.runs)
                                 for k in KS if r.n_steps > k}
        # A frontier judge's request-only score, entered at every measured prefix the run reaches, so the same
        # replay and calibration as its prefix scores apply.
        for j, request in ctx.request.items():
            sources[f"{j}|C2"] = {(corpus, k, r.key_str): request[(corpus, None, r.key_str)]
                                  for r in board.runs for k in KS
                                  if r.n_steps > k and (corpus, None, r.key_str) in request}
        res[corpus] = {}
        for name, score in sources.items():
            delivered, missing = [], 0
            for r in board.runs:
                d = []
                for k in KS:
                    if r.n_steps > k:
                        s = score.get((corpus, k, r.key_str))
                        if s is None:
                            missing += 1
                        else:
                            d.append((k, s))
                delivered.append(d)
            assert not missing, (corpus, name, missing)
            alert_k, cutoffs = m2.replay(board, fold, delivered, ctx.folds.n_folds)
            out = {}
            for lab, cls in ((1, "failed"), (0, "successful")):
                ids = [i for i in range(len(y)) if y[i] == lab]
                al = [i for i in ids if alert_k[i] is not None]
                rem = [steps[i] - alert_k[i] for i in al]
                fr = remaining_fractions([steps[i] for i in al], [alert_k[i] for i in al])
                out[cls] = {"n_runs": len(ids), "n_alerted": len(al), "fraction_alerted": len(al) / len(ids),
                            "remaining_median": float(statistics.median(rem)) if rem else None,
                            "remaining_mean": float(statistics.mean(rem)) if rem else None,
                            "fraction_remaining": summarize_fractions(fr) if lab == 1 else {
                                "median": float(np.median(fr)) if fr else None, "mean": float(np.mean(fr)) if fr else None,
                                "n": len(fr)},
                            "alert_k_counts": {str(k): int(c) for k, c in sorted(
                                collections.Counter(alert_k[i] for i in al).items())}}
            out["folds_without_cutoff"] = sum(1 for c in cutoffs.values() if c["cutoff"] is None)
            res[corpus][name] = out
            st = stored.get(corpus, {}).get(name)
            if st and "summary" in st:
                for cls in ("failed", "successful"):
                    a, b = out[cls], st["summary"][cls]
                    for mine, theirs, lab in ((a["n_alerted"], b["n_alerted"], "n_alerted"),
                                              (a["remaining_median"], b["decisions_remaining_median"], "median"),
                                              (a["remaining_mean"], b["decisions_remaining_mean"], "mean")):
                        cmp["cells"] += 1
                        same = (mine is None and theirs is None) or (mine is not None and theirs is not None
                                                                     and abs(mine - theirs) < 1e-9)
                        if not same:
                            cmp["mismatches"].append({"cell": f"{corpus}/{name}/{cls}/{lab}", "mine": mine,
                                                      "stored": theirs})
    return res, cmp


def slice_d(d: dict) -> dict:
    """Item d as the figure source stores it: the original wrote ``json.dumps(rnd(res, 10), indent=1)`` to
    extra_numbers.json (every float to ten decimals), and the slice keeps the note and the ``d`` entry."""
    stored = json.loads(json.dumps(rnd({"d": d}, 10), indent=1))
    return {"_note": SLICE_NOTE, "d": stored["d"]}
