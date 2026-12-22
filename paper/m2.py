"""M2: first alert at a 5% budget, for the fixed readers (every R3 judge and R2a), as the plan states it.

Replay. A run delivers its score from strict grid cut k (n_steps > k) at assistant decision idx k, the
first decision made after that prefix, so each grid score is consumed when it arrives and the alert
decision at idx k uses only the prefix through k. POST raises no alert.

Calibration, per outer fold. A delivered score s at k is mapped to its conservative upper-tail
probability among the successful calibration runs' delivered scores from the same k,
(1 + number at least as large) / (1 + number available); an empty pool gives one. For a calibration run
the pool leaves out that run and, on tau-bench, every other run of its (domain, task_id) task; a held-out
run uses all successful calibration runs with a score from that k. A run's lifetime score is its minimum
tail probability (one with no delivered score). The cutoff is the largest observed lifetime score of a
calibration run whose inclusive alert set (calibration runs with a delivered score at or below it, ties
kept together) contains at most 5% of all successful calibration runs; if none qualifies the reader
raises no alert in that fold. The cutoff is applied once to the held-out runs, at their first delivered
score whose tail probability is at or below it.

Reported per reader and corpus: runs receiving any score by class, the fraction of all successful runs
alerted, the fraction of all failed runs alerted, and the assistant decisions remaining at the first
alert (n_steps - k, counting the pending one).

Vendored from experiments/catchbench-impact/r3/m2.py for the standalone replay: ``replay``, ``summarize``, and
the loop of ``build`` are the original's; only the imports, the file paths, and the data layer differ. ``replay``
also takes two keyword arguments the original lacks, ``ks`` and ``candidates``; their defaults give the original
rule, and ``paper/alert_reference.py`` uses them for the finished-trace and passed-only references.
"""
import bisect
import collections
import json
import statistics

from .run_r3 import DATA, JUDGES, KS, load_answers

BUDGET = 0.05


def count_ge(sorted_vals, s):
    return len(sorted_vals) - bisect.bisect_left(sorted_vals, s)


def tail_p(n_ge, n):
    return (1 + n_ge) / (1 + n)


def replay(board, fold, delivered, n_folds, budget=BUDGET, ks=KS, candidates="all"):
    """delivered[i] = [(k, score), ...] ascending in k. Returns per-run alert k (or None) and fold cutoffs.

    ``ks`` are the looks a score can come from (the grid by default; ``("post",)`` for one look at the finished
    trace). ``candidates="all"`` (the original) tries the lifetime score of every calibration run as the cutoff;
    ``"passed"`` tries only those of the successful calibration runs. Either way the cutoff keeps at most
    ``budget`` of the successful calibration runs at or below it.
    """
    if candidates not in ("all", "passed"):
        raise ValueError(f"candidates must be 'all' or 'passed', not {candidates!r}")
    y = [r.label for r in board.runs]
    group = board.group_strs()
    n = len(board.runs)
    alert_k = [None] * n
    cutoffs = {}
    for f in range(n_folds):
        calib = [i for i in range(n) if fold[i] != f]
        held = [i for i in range(n) if fold[i] == f]
        pool = {k: sorted(s for i in calib if y[i] == 0 for kk, s in delivered[i] if kk == k) for k in ks}
        # successful calibration scores per (group, k), for the leave-out on the calibration side
        by_group = collections.defaultdict(list)
        for i in calib:
            if y[i] == 0:
                for k, s in delivered[i]:
                    by_group[(group[i], k)].append(s)
        lifetime = {}
        for i in calib:
            if not delivered[i]:
                continue
            best = 1.0
            for k, s in delivered[i]:
                out = by_group.get((group[i], k), [])
                n_avail = len(pool[k]) - len(out)
                n_ge = count_ge(pool[k], s) - sum(1 for v in out if v >= s)
                best = min(best, tail_p(n_ge, n_avail))
            lifetime[i] = best
        n_succ = sum(1 for i in calib if y[i] == 0)
        cut = None
        for c in sorted(set(v for i, v in lifetime.items() if candidates == "all" or y[i] == 0)):
            n_alert_succ = sum(1 for i, v in lifetime.items() if v <= c and y[i] == 0)
            if n_alert_succ <= budget * n_succ:
                cut = c
            else:
                break
        cutoffs[f] = {"cutoff": cut, "n_successful_calibration": n_succ,
                      "calibration_successful_alerted": (sum(1 for i, v in lifetime.items() if cut is not None
                                                             and v <= cut and y[i] == 0))}
        if cut is None:
            continue
        for i in held:
            for k, s in delivered[i]:
                if tail_p(count_ge(pool[k], s), len(pool[k])) <= cut:
                    alert_k[i] = k
                    break
    return alert_k, cutoffs


def summarize(board, delivered, alert_k):
    y = [r.label for r in board.runs]
    steps = [r.n_steps for r in board.runs]
    out = {}
    for lab, name in ((0, "successful"), (1, "failed")):
        idx = [i for i in range(len(y)) if y[i] == lab]
        alerted = [i for i in idx if alert_k[i] is not None]
        remaining = [steps[i] - alert_k[i] for i in alerted]
        out[name] = {"n_runs": len(idx), "n_with_score": sum(1 for i in idx if delivered[i]),
                     "n_alerted": len(alerted), "fraction_alerted": len(alerted) / len(idx),
                     "decisions_remaining_median": statistics.median(remaining) if remaining else None,
                     "decisions_remaining_mean": statistics.mean(remaining) if remaining else None,
                     "alert_k_counts": dict(sorted(collections.Counter(alert_k[i] for i in alerted).items()))}
    return out



def build(names=None):
    """The M2 result for ``names`` (default: every judge with answers), the dict ``main`` wrote as JSON."""
    from .boards import load_boards, load_folds

    boards, folds = load_boards(), load_folds()
    names = names or [n for n, p in JUDGES.items() if p.exists()]
    readers = {}
    r2a = {}
    for line in open(DATA / "r2_scores.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["k"] != "post":
            r2a[(r["corpus"], r["k"], r["run_key"])] = float(r["r2a"])
    readers["R2a"] = r2a
    for name in names:
        readers[name] = load_answers(JUDGES[name])[0]

    res = {}
    for corpus in ("swegym", "taubench"):
        board = boards[corpus]
        fold = folds.outer_ids(board)
        res[corpus] = {}
        for name, score in readers.items():
            delivered, missing = [], 0
            for run in board.runs:
                d = []
                for k in KS:
                    if run.n_steps > k:
                        s = score.get((corpus, k, run.key_str))
                        if s is None:
                            missing += 1
                        else:
                            d.append((k, s))
                delivered.append(d)
            if missing:
                res[corpus][name] = {"skipped": f"{missing} grid scores missing"}
                continue
            alert_k, cutoffs = replay(board, fold, delivered, folds.n_folds)
            res[corpus][name] = {"summary": summarize(board, delivered, alert_k), "fold_cutoffs": cutoffs}
    return res
