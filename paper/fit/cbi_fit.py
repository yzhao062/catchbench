"""The fitting procedure of the trained text readers.

R2b and R5 use the same fitting procedure with different features: TF-IDF for R2b and frozen embeddings for R5.

Per fit (one head, one training partition, one point k):

1. Sources. A source (agent-model file, or SWE-Gym run_id) without both classes among its surviving
   runs is dropped. Each retained source s weights class y by ``n_s / (2 n_{s,y})``, so the source keeps
   its sample-size weight with balanced classes (``source_class_weights``).
2. Model. L2 logistic regression (lbfgs, intercept, ``sample_weight`` = the weights above) on the
   features. The feature map is built by a callable (``factory``) and FIT ONLY ON THE TRAINING ROWS of
   that fit: for TF-IDF the vocabulary and the IDF come from the retained training texts of the fit,
   including inside each inner training split. Held-out text (inner validation rows, the board runs
   that are scored) is only ``transform``-ed.
3. C. Chosen from ``C_GRID`` by inner cross-validated log loss: for each inner fold g, fit on the
   partition's rows of the other inner folds (step 1 and 2 again, features refit), score the rows of
   fold g, and sum the per-row log loss over the five folds; the loss at C is that sum over all
   validation rows at k divided by their number (pooled over folds, unweighted). The smallest C with
   the lowest loss wins a tie. The head at k is then refit on the whole partition with that C.
4. Substitution. A fit whose training rows retain no source with both classes uses the head
   (features, weights, C) of the nearest smaller point that has one. The grid points are ordered
   4, 6, 8, 12, 16, 24, 32, "post", and "post" substitutes the nearest valid grid k. The rule applies
   to the final fit and to every inner fit; every substitution is returned in the log.
5. Partition. The caller builds the partition: tau-bench restricts the outside pool to the fit's
   training task IDs and gives each row the inner fold of its (domain, task_id); SWE-Gym passes the
   outside pool once, with the given inner folds, and the head is reused for every board fold.
   ``assert_disjoint`` is the guard the callers use.

``fit_partitions`` is deterministic: no random number is drawn, lbfgs is deterministic, and the
parallel jobs are independent and gathered in submission order.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

# The macOS BLAS raises spurious matmul RuntimeWarnings inside scikit-learn's logistic regression; the scores are
# unaffected (as in paper.published.rjudge). Set here so the joblib workers, which import this module, inherit it.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

POST = "post"
KS = (4, 6, 8, 12, 16, 24, 32)
POINTS = KS + (POST,)

# Same grid for every reader (R2b, R5). Seven values, 1e-3 .. 1e3.
C_GRID = tuple(float(10.0 ** e) for e in range(-3, 4))
MAX_ITER = 2000


# --------------------------------------------------------------------------------------------
# Rows and feature maps
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Row:
    """One training row at one point. ``item`` is what the feature map reads (the fitted text for
    R2b; an index into the embedding matrix for R5)."""
    key: str
    item: object
    label: int          # 1 = failed
    source: str         # agent-model file (tau-bench) or run_id (SWE-Gym)
    group: str          # "domain|task_id" (tau-bench) or instance_id (SWE-Gym)
    inner: int          # inner fold id of this row inside the partition


@dataclass
class Partition:
    """One training partition and what its heads score.

    ``rows_by_k[k]`` are the partition's training rows that survive at point k (strict rule).
    ``score_items[k]`` are the items the heads of this partition score at point k (held-out board
    runs of the outer fold on tau-bench, all board runs on SWE-Gym). ``meta`` is copied to the log.
    """
    corpus: str
    outer_fold: int | None
    rows_by_k: dict
    score_items: dict
    meta: dict = field(default_factory=dict)


class TfidfFeatures:
    """TF-IDF feature map for R2b. A new object per fit; ``fit_transform`` sees only training text.

    Choices fixed before scoring: lowercase word unigrams (sklearn's default token pattern),
    ``min_df=2`` counted on the training texts of the fit, sublinear term frequency, smooth IDF, L2 row
    normalisation.
    """

    def __init__(self, min_df: int = 2, sublinear_tf: bool = True):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w\w+\b", min_df=min_df,
                                   sublinear_tf=sublinear_tf, dtype=np.float64)

    def fit_transform(self, items):
        return self.vec.fit_transform(items)

    def transform(self, items):
        return self.vec.transform(items)

    @property
    def vocabulary(self) -> dict:
        return self.vec.vocabulary_


class ArrayFeatures:
    """Feature map for R5 (and for the tests): items are row indices into a fixed, frozen matrix.
    Nothing is fitted, so nothing can leak."""

    def __init__(self, matrix):
        self.matrix = matrix

    def fit_transform(self, items):
        return self.matrix[np.asarray(items, dtype=np.int64)]

    def transform(self, items):
        return self.matrix[np.asarray(items, dtype=np.int64)]

    @property
    def vocabulary(self) -> dict:
        return {}


# --------------------------------------------------------------------------------------------
# Sources and weights
# --------------------------------------------------------------------------------------------

def source_class_counts(rows: Sequence[Row]) -> dict:
    out: dict = {}
    for r in rows:
        slot = out.setdefault(r.source, {"neg": 0, "pos": 0})
        slot["pos" if r.label == 1 else "neg"] += 1
    return out


def source_summary(rows: Sequence[Row]) -> dict:
    """Counts by source and class, retained flag, weights, and the retained class totals."""
    counts = source_class_counts(rows)
    by_source = {}
    tot_neg = tot_pos = 0
    for s in sorted(counts):
        n0, n1 = counts[s]["neg"], counts[s]["pos"]
        keep = n0 > 0 and n1 > 0
        n = n0 + n1
        by_source[s] = {"neg": n0, "pos": n1, "retained": keep,
                        "weight_neg": n / (2.0 * n0) if keep else None,
                        "weight_pos": n / (2.0 * n1) if keep else None}
        if keep:
            tot_neg += n0
            tot_pos += n1
    retained = [s for s, v in by_source.items() if v["retained"]]
    return {"n_rows": len(rows), "by_source": by_source, "retained_sources": retained,
            "dropped_sources": [s for s in by_source if s not in retained],
            "retained_neg": tot_neg, "retained_pos": tot_pos,
            "has_both": bool(retained)}


def source_class_weights(rows: Sequence[Row]):
    """(keep mask, weight per row) for one fit: drop sources without both classes, weight class y of
    retained source s by n_s / (2 n_{s,y})."""
    summ = source_summary(rows)["by_source"]
    keep = np.zeros(len(rows), dtype=bool)
    w = np.zeros(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        e = summ[r.source]
        if e["retained"]:
            keep[i] = True
            w[i] = e["weight_pos"] if r.label == 1 else e["weight_neg"]
    return keep, w


def assert_disjoint(train_keys, held_out_keys, train_groups=None, held_out_groups=None, what=""):
    """Leakage guard: no held-out run, and no run of a held-out group, in a training set."""
    bad = set(train_keys) & set(held_out_keys)
    if bad:
        raise AssertionError(f"{what}: {len(bad)} held-out runs are in the training set, e.g. {sorted(bad)[:2]}")
    if train_groups is not None:
        badg = set(train_groups) & set(held_out_groups)
        if badg:
            raise AssertionError(f"{what}: {len(badg)} held-out groups have training runs, e.g. {sorted(badg)[:2]}")


# --------------------------------------------------------------------------------------------
# One fit (worker side)
# --------------------------------------------------------------------------------------------

def _fit_features_and_models(factory, rows, grid, only_C=None):
    """Fit features on the retained rows of ``rows`` and one LR per C. Returns (features, {C: model},
    stats). Runs in a worker."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    keep, w = source_class_weights(rows)
    items = [r.item for r, kp in zip(rows, keep) if kp]
    y = np.array([r.label for r, kp in zip(rows, keep) if kp], dtype=np.int64)
    wk = w[keep]
    if len(np.unique(y)) < 2:
        raise ValueError("fit without both classes; the caller must substitute first")
    feats = factory()
    X = feats.fit_transform(items)
    models = {}
    n_iter = 0
    nonconv = 0
    for C in ([only_C] if only_C is not None else list(grid)):
        # L2 is the default penalty; scikit-learn 1.10 no longer accepts the penalty argument.
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER, fit_intercept=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m.fit(X, y, sample_weight=wk)
        nonconv += int(any(issubclass(c.category, ConvergenceWarning) for c in caught))
        n_iter = max(n_iter, int(np.max(m.n_iter_)))
        models[C] = m
    vocab = getattr(feats, "vocabulary", {})
    stats = {"n_fit_rows": int(len(y)), "vocab_size": int(len(vocab)), "max_n_iter": n_iter,
             "n_nonconverged": nonconv}
    return feats, models, stats, vocab


def _inner_task(factory, grid, train_rows, targets, debug):
    """Inner fold g at effective point k_eff: fit on ``train_rows``, score ``targets`` = list of
    (k_target, items, labels). Returns summed log loss per (k_target, C)."""
    feats, models, stats, vocab = _fit_features_and_models(factory, train_rows, grid)
    loss = {}
    nval = {}
    for k_t, items, labels in targets:
        n = len(items)
        nval[k_t] = n
        if n == 0:
            loss[k_t] = np.zeros(len(grid))
            continue
        Xv = feats.transform(items)
        sgn = np.where(np.asarray(labels) == 1, 1.0, -1.0)
        loss[k_t] = np.array([float(np.logaddexp(0.0, -sgn * models[C].decision_function(Xv)).sum())
                              for C in grid])
    out = {"loss": loss, "nval": nval, "stats": stats}
    if debug:
        out["vocab"] = set(vocab)
    return out


def _final_task(factory, grid, train_rows, C, targets, debug):
    """Final fit of one head on a whole partition with the chosen C; score ``targets`` = list of
    (k_target, items)."""
    feats, models, stats, vocab = _fit_features_and_models(factory, train_rows, grid, only_C=C)
    model = models[C]
    scores = {}
    for k_t, items in targets:
        if len(items) == 0:
            scores[k_t] = np.zeros(0)
        else:
            scores[k_t] = np.asarray(model.decision_function(feats.transform(items)), dtype=np.float64)
    out = {"scores": scores, "stats": stats}
    if debug:
        out["vocab"] = set(vocab)
    return out


# --------------------------------------------------------------------------------------------
# Substitution
# --------------------------------------------------------------------------------------------

def effective_points(valid: dict, points: Sequence) -> dict:
    """point -> the point whose head is used: itself if its fit retains a both-class source, else the
    nearest smaller point that does. Raises when there is none."""
    out = {}
    last = None
    for p in points:
        if valid[p]:
            out[p] = p
            last = p
        else:
            if last is None:
                raise RuntimeError(f"no valid smaller point to substitute for {p!r}")
            out[p] = last
    return out


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------

def fit_partitions(partitions: Sequence[Partition], factory: Callable, points: Sequence = POINTS,
                   grid: Sequence[float] = C_GRID, n_inner: int = 5, n_jobs: int = 1,
                   debug: bool = False):
    """Fit one head per point for every partition, choose C by inner log loss, score the partition's
    ``score_items``.

    Returns ``(scores, log, debug_info)``: ``scores[i][k]`` is an array aligned with
    ``partitions[i].score_items[k]``; ``log`` has one entry per (partition, point); ``debug_info``
    (only with ``debug=True``) holds the vocabularies of every fit for the leakage tests.
    """
    from joblib import Parallel, delayed

    points = list(points)
    grid = tuple(grid)
    # ---- list the inner fits and the final fits (cheap: counts only)
    inner_jobs = []     # (pi, g, k_eff, train_rows, targets)
    final_plan = {}     # (pi, k_eff) -> list of requested k
    inner_eff = {}      # (pi, g) -> {k: k_eff}
    final_eff = {}      # pi -> {k: k_eff}
    for pi, part in enumerate(partitions):
        for k in points:
            for r in part.rows_by_k[k]:
                if not 0 <= r.inner < n_inner:
                    raise ValueError(f"row {r.key} has inner fold {r.inner}")
        fvalid = {k: source_summary(part.rows_by_k[k])["has_both"] for k in points}
        final_eff[pi] = effective_points(fvalid, points)
        for g in range(n_inner):
            ivalid = {k: source_summary([r for r in part.rows_by_k[k] if r.inner != g])["has_both"]
                      for k in points}
            inner_eff[(pi, g)] = effective_points(ivalid, points)
            per_eff: dict = {}
            for k in points:
                ke = inner_eff[(pi, g)][k]
                val = [r for r in part.rows_by_k[k] if r.inner == g]
                per_eff.setdefault(ke, []).append((k, [r.item for r in val], [r.label for r in val]))
            for ke, targets in per_eff.items():
                train = [r for r in part.rows_by_k[ke] if r.inner != g]
                inner_jobs.append((pi, g, ke, train, targets))

    res_inner = Parallel(n_jobs=n_jobs)(
        delayed(_inner_task)(factory, grid, train, targets, debug) for (_, _, _, train, targets) in inner_jobs)

    # ---- choose C per partition and point
    loss_sum = {}   # (pi, k) -> array over grid
    nval = {}
    inner_stats = {}
    dbg = {"inner_vocab": [], "final_vocab": []} if debug else None
    for (pi, g, ke, train, targets), res in zip(inner_jobs, res_inner):
        inner_stats.setdefault((pi, ke), []).append(res["stats"])
        for k_t, arr in res["loss"].items():
            loss_sum[(pi, k_t)] = loss_sum.get((pi, k_t), 0.0) + arr
            nval[(pi, k_t)] = nval.get((pi, k_t), 0) + res["nval"][k_t]
        if debug:
            dbg["inner_vocab"].append({"partition": pi, "inner_fold": g, "k_eff": ke,
                                       "vocab": res["vocab"],
                                       "val_keys": {k_t: [r.key for r in partitions[pi].rows_by_k[k_t] if r.inner == g]
                                                    for k_t, _, _ in targets},
                                       "train_keys": [r.key for r in train]})
    chosen_C = {}
    loss_by_C = {}
    for (pi, k), s in loss_sum.items():
        n = nval[(pi, k)]
        if n == 0:
            raise RuntimeError(f"partition {pi} point {k!r} has no inner validation rows")
        lv = s / n
        loss_by_C[(pi, k)] = lv
        chosen_C[(pi, k)] = grid[int(np.argmin(lv))]     # argmin returns the first = smallest C on ties

    # ---- final fits (one per partition and valid point) with all requests that substitute to it
    final_jobs = []
    for pi, part in enumerate(partitions):
        by_eff: dict = {}
        for k in points:
            by_eff.setdefault(final_eff[pi][k], []).append(k)
        for ke, ks_req in by_eff.items():
            targets = [(k, part.score_items.get(k, [])) for k in ks_req]
            final_jobs.append((pi, ke, part.rows_by_k[ke], chosen_C[(pi, ke)], targets))
    res_final = Parallel(n_jobs=n_jobs)(
        delayed(_final_task)(factory, grid, rows, C, targets, debug) for (_, _, rows, C, targets) in final_jobs)

    scores = [dict() for _ in partitions]
    final_stats = {}
    for (pi, ke, rows, C, targets), res in zip(final_jobs, res_final):
        final_stats[(pi, ke)] = res["stats"]
        for k_t, arr in res["scores"].items():
            scores[pi][k_t] = arr
        if debug:
            dbg["final_vocab"].append({"partition": pi, "k_eff": ke, "vocab": res["vocab"],
                                       "train_keys": [r.key for r in rows]})

    # ---- log
    log = []
    for pi, part in enumerate(partitions):
        for k in points:
            ke = final_eff[pi][k]
            summ = source_summary(part.rows_by_k[ke])
            C = chosen_C[(pi, ke)]
            ci = grid.index(C)
            inner_subs = sorted(g for g in range(n_inner) if inner_eff[(pi, g)][k] != k)
            log.append({
                "corpus": part.corpus, "outer_fold": part.outer_fold, "k": k, "requested_k": k,
                "effective_k": ke, "substituted": ke != k,
                "inner_substitutions": [{"inner_fold": g, "requested_k": k, "effective_k": inner_eff[(pi, g)][k]}
                                        for g in inner_subs],
                "n_training_rows_requested_k": len(part.rows_by_k[k]),
                "n_training_rows_head": summ["n_rows"],
                "retained_sources": summ["retained_sources"], "dropped_sources": summ["dropped_sources"],
                "n_retained_sources": len(summ["retained_sources"]),
                "retained_neg": summ["retained_neg"], "retained_pos": summ["retained_pos"],
                "by_source": summ["by_source"],
                "chosen_C": C, "C_grid": list(grid),
                "inner_logloss": float(loss_by_C[(pi, ke)][ci]),
                "inner_logloss_at_requested_k": float(loss_by_C[(pi, k)][ci]),
                "inner_logloss_by_C": [float(v) for v in loss_by_C[(pi, ke)]],
                "inner_n_val": int(nval[(pi, ke)]),
                "n_scored": int(len(part.score_items.get(k, []))),
                "final_fit": final_stats[(pi, ke)],
                "inner_fits_max_n_iter": max(s["max_n_iter"] for s in inner_stats[(pi, ke)]),
                "inner_fits_n_nonconverged": sum(s["n_nonconverged"] for s in inner_stats[(pi, ke)]),
                **part.meta,
            })
    return scores, log, dbg
