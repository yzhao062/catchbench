"""Evaluation protocols aligned line by line with the GRADE originals.

The folds, seeds and metrics stay in CatchBench; the library supplies only the estimator
called inside each fold. Only the fold loops are rewritten here, because the originals
construct their own scikit-learn model inside the loop. Fold assignment, prefix truncation
and the ranking metrics are imported from GRADE and CatchBench unchanged. The parity harness
in the auditable repository (``benchmarks/catchbench_parity``) compared each loop with its
original, using the original model, before any library model was put inside it.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from catchbench import fold_injection as _fi

SEEDS = range(5)  # GRADE agent_failure_detection.SEEDS and agent_failure_localization.SEEDS


def run_cv_auc(make_detector: Callable[[], Any], X: Any, y: Any, seeds=SEEDS, n_splits: int = 5):
    """ROC-AUC per (seed, fold), shape (n_seeds, n_folds). Mirrors GRADE ``_cv`` at
    3839a57: ``StratifiedKFold(5, shuffle=True, random_state=s)`` per seed, a fresh
    estimator per fold, and ``cross_val_score(scoring="roc_auc")``, which scores a binary
    classifier through ``decision_function``. ``X`` is a feature matrix or a list of traces;
    either is indexed by the fold's sorted row indices, as ``cross_val_score`` does."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    rows = []
    for s in seeds:
        fold_aucs = []
        # StratifiedKFold(n_splits, shuffle=True, random_state=s) unless an assignment is injected
        for train, test in _fi.split_pairs(np.zeros((len(y), 1)), y, s):
            det = make_detector()
            det.fit(_take(X, train), y[train])
            fold_aucs.append(roc_auc_score(y[test], det.decision_function(_take(X, test))))
        rows.append(fold_aucs)
    return np.array(rows)


def run_cv_value(make_detector: Callable[[], Any], X: Any, y: Any, seeds=SEEDS, n_splits: int = 5) -> float:
    """The board value of a supervised reader: the mean of ``run_cv_auc`` by default, and under an
    injected fold assignment the mean over the seeds of the within-fold AUC of that seed's held-out
    scores (``catchbench.fold_injection``)."""
    if _fi.active() is None:
        return float(run_cv_auc(make_detector, X, y, seeds, n_splits).mean())
    y = np.asarray(y)
    fold = _fi.active().fold_ids(y)
    per_seed = []
    for s in seeds:
        oof = np.full(len(y), np.nan)
        for train, test in _fi.split_pairs(np.zeros((len(y), 1)), y, s):
            det = make_detector()
            det.fit(_take(X, train), y[train])
            oof[test] = det.decision_function(_take(X, test))
        per_seed.append(_fi.within_fold_auc(y, oof, fold))
    return float(np.mean(per_seed))


def _take(X: Any, idx):
    if hasattr(X, "shape"):
        return X[idx]
    return [X[i] for i in idx]


def step_oof_scores(make_localizer: Callable[[], Any], traces: Sequence[Any], mistakes: Sequence[int],
                    groups, seed: int) -> np.ndarray:
    """Out-of-fold step scores in pooled order (runs in order, steps within a run in
    order). Mirrors GRADE ``_oof_scores``: GRADE's own grouped folds, one model per fold fit
    on the training runs, and one batched prediction over the test runs in pooled order.
    ``mistakes[r]`` is the ``idx`` of run ``r``'s decisive step."""
    from agent_failure_localization import _grouped_folds

    groups = np.asarray(groups)
    scores = np.full(len(groups), np.nan)
    for test in _grouped_folds(groups, 5, seed):
        test_runs = sorted(set(groups[test].tolist()))
        train_runs = sorted(set(groups[~test].tolist()))
        loc = make_localizer()
        loc.fit([traces[r] for r in train_runs], [mistakes[r] for r in train_runs])
        per_run = loc.step_scores_batch([traces[r] for r in test_runs])
        scores[test] = np.concatenate([np.asarray(v, dtype=float) for v in per_run])
    return scores


def gsafeguard_cv_aucs(make_detector: Callable[[int], Any], graphs: Sequence[Any], y: Any, *, seed: int = 0,
                       n_splits: int = 5, n_seeds: int = 3) -> list:
    """Held-out ROC-AUC of every usable (seed, fold), in loop order. Mirrors CatchBench
    ``agent_detectors.gsafeguard_cv_auc`` at 0.1.2 line by line: ``StratifiedKFold(n_splits,
    shuffle=True, random_state=seed + s)`` for each of ``n_seeds`` seeds, folds with a single
    class in the training or held-out part skipped, and a network built per fold with torch
    seeded ``seed + s``. ``make_detector(fold_seed)`` returns a fresh estimator seeded with
    ``fold_seed``; the original's ``seed + s`` serves both as fold seed and as torch seed. The
    board value is ``float(np.mean(aucs))``, or 0.5 when the list is empty (too few runs or
    one class), as in the original."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    n_runs = len(graphs)
    if n_runs < n_splits or len(set(y.tolist())) < 2:
        return []
    aucs = []
    for s in range(n_seeds):
        # StratifiedKFold(n_splits, shuffle=True, random_state=seed + s) unless an assignment is injected
        for tr, te in _fi.split_pairs(np.zeros(n_runs), y, seed + s):
            if len(set(y[tr].tolist())) < 2 or len(set(y[te].tolist())) < 2:
                continue  # skip degenerate single-class folds
            det = make_detector(seed + s)
            det.fit([graphs[int(i)] for i in tr], y[tr])
            aucs.append(roc_auc_score(y[te], det.decision_function([graphs[int(i)] for i in te])))
    return aucs


def gsafeguard_cv_value(make_detector: Callable[[int], Any], graphs: Sequence[Any], y: Any, *, seed: int = 0,
                        n_splits: int = 5, n_seeds: int = 3) -> float:
    """The board value of G-Safeguard: ``float(np.mean(aucs))`` (0.5 when no fold is usable) by
    default, and under an injected fold assignment the mean over the ``n_seeds`` initializations of
    the within-fold AUC of that initialization's held-out scores."""
    if _fi.active() is None:
        aucs = gsafeguard_cv_aucs(make_detector, graphs, y, seed=seed, n_splits=n_splits, n_seeds=n_seeds)
        return float(np.mean(aucs)) if aucs else 0.5
    y = np.asarray(y)
    n_runs = len(graphs)
    if n_runs < n_splits or len(set(y.tolist())) < 2:
        return 0.5
    fold = _fi.active().fold_ids(y)
    per_seed = []
    for s in range(n_seeds):
        oof = np.full(n_runs, np.nan)
        for tr, te in _fi.split_pairs(np.zeros(n_runs), y, seed + s):
            if len(set(y[tr].tolist())) < 2 or len(set(y[te].tolist())) < 2:
                continue
            det = make_detector(seed + s)
            det.fit([graphs[int(i)] for i in tr], y[tr])
            oof[te] = det.decision_function([graphs[int(i)] for i in te])
        per_seed.append(_fi.within_fold_auc(y, oof, fold))
    return float(np.mean(per_seed))
