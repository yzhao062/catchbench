"""Two references for the M2 first alert, at the same 5% budget and for the same fixed readers (new in the release).

``finished_trace``: the M2 rule of ``paper/m2.py`` given one look per run, its whole-trace (POST) score. The
pool, the leave-out of the run's task group, and the cutoff are those of M2 with the grid replaced by that one
look, so every run, short or long, is alerted or not from its finished trace.

``passed_only_cutoffs``: the M2 live replay with the cutoff candidates restricted to the lifetime scores of the
successful calibration runs. M2 tries the lifetime score of every calibration run; both keep at most 5% of the
successful calibration runs at or below the cutoff.

``top_score`` counts, per class, the runs whose whole-trace score equals the largest whole-trace score the reader
gave on that corpus, so a reader can see how many passed runs share the top score with failed ones.
"""
import json

from . import m2
from .run_r3 import DATA, JUDGES, KS, POST, load_answers


def _classes(board, alerted):
    y = [r.label for r in board.runs]
    out = {}
    for lab, name in ((0, "successful"), (1, "failed")):
        idx = [i for i in range(len(y)) if y[i] == lab]
        hit = sum(1 for i in idx if alerted[i])
        out[name] = {"n_runs": len(idx), "n_alerted": hit, "fraction_alerted": hit / len(idx)}
    return out


def build(names):
    """The two references for R2a and ``names``, per corpus, in the order of ``m2.build``."""
    from .boards import load_boards, load_folds

    boards, folds = load_boards(), load_folds()
    readers = {}
    r2a = {}
    for line in open(DATA / "r2_scores.jsonl", encoding="utf-8"):
        r = json.loads(line)
        k = r["k"] if r["k"] == POST else int(r["k"])
        r2a[(r["corpus"], k, r["run_key"])] = float(r["r2a"])
    readers["R2a"] = r2a
    for name in names:
        readers[name] = load_answers(JUDGES[name])[0]

    res = {}
    for corpus in ("swegym", "taubench"):
        board = boards[corpus]
        fold = folds.outer_ids(board)
        y = [r.label for r in board.runs]
        res[corpus] = {}
        for name, score in readers.items():
            live = [[(k, score[(corpus, k, run.key_str)]) for k in KS if run.n_steps > k] for run in board.runs]
            post = [[(POST, score[(corpus, POST, run.key_str)])] for run in board.runs]

            alert_post, cut_post = m2.replay(board, fold, post, folds.n_folds, ks=(POST,))
            top = max(d[0][1] for d in post)
            at_top = [d[0][1] == top for d in post]
            alert_po, cut_po = m2.replay(board, fold, live, folds.n_folds, candidates="passed")
            res[corpus][name] = {
                "finished_trace": {**_classes(board, [a is not None for a in alert_post]),
                                   "fold_cutoffs": cut_post},
                "top_score": {"value": top,
                              "successful": sum(1 for i in range(len(y)) if at_top[i] and y[i] == 0),
                              "failed": sum(1 for i in range(len(y)) if at_top[i] and y[i] == 1)},
                "passed_only_cutoffs": {"summary": m2.summarize(board, live, alert_po), "fold_cutoffs": cut_po},
            }
    return res
