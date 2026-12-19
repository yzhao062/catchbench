"""r3: M1 and M3 for the zero-shot judges (R3) and M1 for R5, beside the structure and surface readers.

Vendored from experiments/catchbench-impact/r3/run_r3.py for the standalone replay (paper/replay.py). The
computation (``build`` and its helpers) is the original's, line for line. Only the imports, the file paths,
and the data layer differ: the judge answers come from ``paper/data/judges/<name>.json.gz`` (rows of
``[corpus, view, k, run_key, parsed, parse_status]``, exported from the original answer files), the boards and
folds from ``paper.boards``, and the saved score tables from ``paper/data/``. The markdown renderer and the
command line of the original are not vendored; ``paper.replay`` writes the JSON.

Every AUC is the within-fold AUC of paper.metrics on the strict survivors (n_steps > k) and on all runs at
POST, with the paired cluster bootstrap shared by every reader. R0 and R-dep come from the G0 bridge
(strict_structural.json), R2a and R2b from r2_scores.jsonl, and each judge from its answers (view "full"),
and R5 from r5_scores.jsonl. A reader enters a point only when every survivor at that point has a score; the
report lists the coverage. R5 is a learned reader with a new head at each point, so it gets M1 and the named
comparisons but no M3 change (plan, Metrics).

Named comparisons (plan, Metrics): each judge against R0 and R-dep (structure) and against R2a and R2b
(surface), with tau-bench also through the within-agent-model AUC. M3 for each judge: the change from each
k to POST on the runs that survive k. Parse failures (invalid replies scored 50) are counted by class.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

KS = (4, 6, 8, 12, 16, 24, 32)
POST = "post"
POINTS = KS + (POST,)
CORPORA = ("swegym", "taubench")

# The six judges; each file holds the rows of one answer file of the original, all views.
JUDGES = {
    "gpt62sol": DATA / "judges" / "gpt62sol.json.gz",
    "claudeopus55": DATA / "judges" / "claudeopus55.json.gz",
    "gemini4neon": DATA / "judges" / "gemini4neon.json.gz",
    "qwen35_27b": DATA / "judges" / "qwen35_27b.json.gz",
    "gptoss120b": DATA / "judges" / "gptoss120b.json.gz",
    "mistral2506": DATA / "judges" / "mistral2506.json.gz",
}
BASE = ("R0", "R-dep", "R2a", "R2b")
CONTROL_POINTS = (4, 12, 24, POST)
# SWE-Gym reference reader (added 2026-11-29 after the R5 inversion): the board keeps the first 188 failed
# runs of one run_id in shard order, so every failed run is from getmoto or mypy. R-repo scores a run by its
# repository's failure rate among the board runs of the other outer folds (add-one smoothing), the request
# alone; the within-repository AUC (pairs share a repository) is the SWE-Gym counterpart of tau-bench's
# within-agent-model AUC.
REF = ("R-repo",)


def repo_of(run_key: str) -> str:
    return run_key.split("|")[1].split("__")[0]


def repo_reader(board, fold):
    """Cross-fitted repository failure rate: for each run, (failed + 1) / (n + 2) over the other folds."""
    repos = [repo_of(r.key_str) for r in board.runs]
    y = [r.label for r in board.runs]
    out = np.empty(len(repos))
    for i, rp in enumerate(repos):
        n = f = 0
        for j, rq in enumerate(repos):
            if rq == rp and fold[j] != fold[i]:
                n += 1
                f += y[j]
        out[i] = (f + 1) / (n + 2)
    return out, np.array(repos)


@lru_cache(maxsize=None)
def _rows(path: Path):
    with gzip.open(path, "rb") as fh:
        return json.loads(fh.read())


def load_answers(path: Path, view: str = "full"):
    """(corpus, k, run_key) -> score, plus parse status, for one judge and one view.

    Same result as the original ``load_answers`` on the answer file the rows were exported from: the same key,
    ``k`` as an int unless it is "post" or None, ``float(parsed)``, the parse status, and the duplicate check.
    """
    score, status = {}, {}
    for corpus, row_view, row_k, run_key, parsed, parse_status in _rows(Path(path)):
        if row_view != view:
            continue
        k = row_k if row_k in (POST, None) else int(row_k)
        key = (corpus, k, run_key)
        if key in score:
            raise ValueError(f"duplicate answer {key} in {path}")
        score[key] = float(parsed)
        status[key] = parse_status
    return score, status


def _ci(boot):
    return boot.interval()


def auc_entry(pb):
    lo, hi = _ci(pb)
    return {"auc": pb.point, "ci_low": lo, "ci_high": hi, "n_undefined": pb.n_undefined,
            "ci_excludes_0_5": bool(lo > 0.5 or hi < 0.5)}


def diff_entry(d):
    lo, hi = _ci(d)
    return {"diff": d.point, "ci_low": lo, "ci_high": hi, "n_undefined": d.n_undefined,
            "ci_excludes_0": bool(lo > 0 or hi < 0)}


def rnd(o, nd=4):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: rnd(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [rnd(v, nd) for v in o]
    return o



def build(judges: dict):
    from . import metrics
    from .boards import load_boards, load_folds

    boards, folds = load_boards(), load_folds()
    struct = json.loads((DATA / "strict_structural.json").read_text())
    r2 = {}
    for line in open(DATA / "r2_scores.jsonl", encoding="utf-8"):
        r = json.loads(line)
        r2[(r["corpus"], r["k"], r["run_key"])] = r
    answers = {name: load_answers(path) for name, path in judges.items()}
    r5 = {}
    r5_path = DATA / "r5_scores.jsonl"
    if r5_path.exists():
        for line in open(r5_path, encoding="utf-8"):
            r = json.loads(line)
            r5[(r["corpus"], r["k"], r["run_key"])] = r["r5"]

    res = {}
    for corpus in CORPORA:
        board = boards[corpus]
        draws = metrics.board_draws(board)
        fold_all = folds.outer_ids(board)
        y_all = board.labels()
        models = board.agent_models() if corpus == "taubench" else None
        repo_score, repos = repo_reader(board, fold_all) if corpus == "swegym" else (None, None)
        out = {"n_boot": draws.n_boot, "points": {}, "m3": {}, "parse": {}}
        for k in POINTS:
            oof = struct["corpora"][corpus]["points"][str(k)]["oof"]
            idx = np.asarray(oof["run_idx"], dtype=np.int64)
            keys = list(oof["keys"])
            assert keys == [board.runs[i].key_str for i in idx]
            sc = {"R0": np.asarray(oof["scores"]["R0"], dtype=float),
                  "R-dep": np.asarray(oof["scores"]["R-dep"], dtype=float),
                  "R2a": np.array([r2[(corpus, k, key)]["r2a"] for key in keys], dtype=float),
                  "R2b": np.array([r2[(corpus, k, key)]["r2b"] for key in keys], dtype=float)}
            if repo_score is not None:
                sc["R-repo"] = repo_score[idx]
            coverage = {}
            if r5:
                got = [r5.get((corpus, k, key)) for key in keys]
                coverage["R5"] = sum(g is not None for g in got)
                if coverage["R5"] == len(keys):
                    sc["R5"] = np.array(got, dtype=float)
            for name, (score, _) in answers.items():
                got = [score.get((corpus, k, key)) for key in keys]
                n_have = sum(g is not None for g in got)
                coverage[name] = n_have
                if n_have == len(keys):
                    sc[name] = np.array(got, dtype=float)
            readers = list(sc)
            judges_here = [n for n in readers if n not in BASE and n not in REF]
            point = metrics.Point(idx, y_all[idx], fold_all[idx], sc)
            boot = metrics.bootstrap_point(draws, point)
            n_fail = int(y_all[idx].sum())
            ent = {"n_runs": int(len(idx)), "n_failed": n_fail, "n_within_fold_pairs": point.pairs.n_pairs,
                   "coverage": coverage,
                   "auc": {n: auc_entry(boot[n]) for n in readers},
                   "diffs": {f"{j}-{b}": diff_entry(metrics.difference(boot[j], boot[b]))
                             for j in judges_here for b in BASE}}
            if corpus == "swegym":
                pr = metrics.Point(idx, y_all[idx], fold_all[idx], sc, group=repos[idx])
                br = metrics.bootstrap_point(draws, pr)
                ent["within_repo"] = {
                    "n_pairs": pr.pairs.n_pairs,
                    "auc": {n: auc_entry(br[n]) for n in readers if n not in REF},
                    "diffs": {f"{j}-{b}": diff_entry(metrics.difference(br[j], br[b]))
                              for j in judges_here for b in BASE}}
            if corpus == "taubench":
                pg = metrics.Point(idx, y_all[idx], fold_all[idx], sc, group=models[idx])
                bg = metrics.bootstrap_point(draws, pg)
                ent["within_agent_model"] = {
                    "n_pairs": pg.pairs.n_pairs,
                    "auc": {n: auc_entry(bg[n]) for n in readers},
                    "diffs": {f"{j}-{b}": diff_entry(metrics.difference(bg[j], bg[b]))
                              for j in judges_here for b in BASE}}
            out["points"][str(k)] = ent
        # M3: the change from k to POST on the runs that survive k, for every judge with both ends
        for name, (score, _) in answers.items():
            out["m3"][name] = {}
            for k in KS:
                idx = board.active(k)
                keys = [board.runs[i].key_str for i in idx]
                a = [score.get((corpus, k, key)) for key in keys]
                b = [score.get((corpus, POST, key)) for key in keys]
                if any(v is None for v in a) or any(v is None for v in b):
                    continue
                pt = metrics.Point(idx, y_all[idx], fold_all[idx],
                                   {"at_k": np.array(a, dtype=float), "post": np.array(b, dtype=float)})
                bt = metrics.bootstrap_point(draws, pt)
                out["m3"][name][str(k)] = {"n_runs": int(len(idx)), "auc_at_k": auc_entry(bt["at_k"]),
                                           "auc_post_same_runs": auc_entry(bt["post"]),
                                           "change_post_minus_k": diff_entry(metrics.difference(bt["post"], bt["at_k"]))}
        # controls on judges with complete C1/C2/C3 rows: full view, C1 (masked), and C2 (request only) on
        # the same runs at each control point, and C3 (end removed) against the full view at POST
        out["controls"] = {}
        out["controls_coverage"] = {}
        if corpus == "swegym":
            out["controls_within_repo"] = {}
        ctrl_idx = {k: (np.arange(len(board)) if k == POST else board.active(k)) for k in CONTROL_POINTS}
        ctrl_keys = {k: [board.runs[i].key_str for i in idx] for k, idx in ctrl_idx.items()}
        for name, path in judges.items():
            ctrl = {v: load_answers(path, v)[0] for v in ("C1", "C2", "C3")}
            full = answers[name][0]
            view_counts = {
                "full": (sum(full.get((corpus, k, key)) is not None for k in CONTROL_POINTS for key in ctrl_keys[k]),
                         sum(len(ctrl_keys[k]) for k in CONTROL_POINTS)),
                "C1": (sum(ctrl["C1"].get((corpus, k, key)) is not None for k in CONTROL_POINTS for key in ctrl_keys[k]),
                       sum(len(ctrl_keys[k]) for k in CONTROL_POINTS)),
                "C2": (sum(ctrl["C2"].get((corpus, None, r.key_str)) is not None for r in board.runs),
                       len(board)),
                "C3": (sum(ctrl["C3"].get((corpus, POST, r.key_str)) is not None for r in board.runs),
                       len(board)),
            }
            cov_rep = {}
            complete_views = set()
            for v, (n_found, n_exp) in view_counts.items():
                ok = n_found == n_exp
                cov_rep[v] = {"found": int(n_found), "expected": int(n_exp), "complete": bool(ok)}
                if ok:
                    complete_views.add(v)
                else:
                    print(f"[{corpus}] controls: skipping {name}/{v} (incomplete coverage: {n_found}/{n_exp})",
                          flush=True)
            out["controls_coverage"][name] = cov_rep
            if "full" not in complete_views or not (complete_views - {"full"}):
                continue
            out["controls"][name] = {}
            if corpus == "swegym":
                out["controls_within_repo"][name] = {}
            for k in CONTROL_POINTS:
                idx = ctrl_idx[k]
                keys = ctrl_keys[k]
                cols = {"full": [full.get((corpus, k, key)) for key in keys],
                        "C1": [ctrl["C1"].get((corpus, k, key)) for key in keys],
                        "C2": [ctrl["C2"].get((corpus, None, key)) for key in keys]}
                if k == POST:
                    cols["C3"] = [ctrl["C3"].get((corpus, POST, key)) for key in keys]
                have = {v: sum(x is not None for x in c) for v, c in cols.items()}
                cols = {v: np.array(c, dtype=float) for v, c in cols.items()
                        if v in complete_views and have[v] == len(keys)}
                ent = {"n_runs": int(len(idx)), "coverage": have}
                if "full" in cols and len(cols) > 1:
                    pairs_ = [(a, b) for a, b in (("full", "C1"), ("full", "C2"), ("C1", "C2"), ("full", "C3"))
                              if a in cols and b in cols]
                    pt = metrics.Point(idx, y_all[idx], fold_all[idx], cols)
                    bt = metrics.bootstrap_point(draws, pt)
                    ent["auc"] = {v: auc_entry(bt[v]) for v in cols}
                    ent["diffs"] = {f"{a}-{b}": diff_entry(metrics.difference(bt[a], bt[b])) for a, b in pairs_}
                    if corpus == "swegym":
                        pr = metrics.Point(idx, y_all[idx], fold_all[idx], cols, group=repos[idx])
                        br = metrics.bootstrap_point(draws, pr)
                        for v in cols:
                            assert abs(br[v].point - metrics.within_fold_auc(
                                y_all[idx], cols[v], fold_all[idx], group=repos[idx])) < 1e-12
                        wr_auc = {v: auc_entry(br[v]) for v in cols}
                        wr_diffs = {f"{a}-{b}": diff_entry(metrics.difference(br[a], br[b])) for a, b in pairs_}
                        ent["within_repo"] = {"auc": wr_auc, "diffs": wr_diffs}
                        out["controls_within_repo"][name][str(k)] = {
                            "n_runs": int(len(idx)),
                            "n_pairs": int(pr.pairs.n_pairs),
                            "coverage": have,
                            "auc": wr_auc,
                            "diffs": wr_diffs,
                        }
                    if corpus == "taubench":
                        pg = metrics.Point(idx, y_all[idx], fold_all[idx], cols, group=models[idx])
                        bg = metrics.bootstrap_point(draws, pg)
                        ent["within_agent_model"] = {
                            "auc": {v: auc_entry(bg[v]) for v in cols},
                            "diffs": {f"{a}-{b}": diff_entry(metrics.difference(bg[a], bg[b])) for a, b in pairs_}}
                out["controls"][name][str(k)] = ent
        # parse failures by judge and class, over the board rows (grid survivors and POST)
        label = {run.key_str: int(run.label) for run in board.runs}
        for name, (_, status) in answers.items():
            c = collections.Counter()
            for (cp, k, key), st in status.items():
                if cp == corpus and key in label:
                    c[(st, label[key])] += 1
            out["parse"][name] = {f"{st}|{'failed' if lab else 'successful'}": n for (st, lab), n in sorted(c.items())}
        res[corpus] = out
    return res

