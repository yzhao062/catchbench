"""Graph anomaly detectors (PyGOD, GUARDIAN, G-Safeguard) through the library.

POST localization reads raw Who&When step lists: the library rebuilds each run's typed graph
and the eight-column step matrix itself. POST detection reads the corpus's typed graphs, which
the library encodes with ``to_pyg``; the five unsupervised detectors score all runs in one fit,
and G-Safeguard runs inside CatchBench's cross-validation (``protocols.gsafeguard_cv_aucs``).
Gold localization reads the injected step lists and the library builds the step graphs.
"""
from __future__ import annotations

import numpy as np

from . import _build, views
from .protocols import gsafeguard_cv_aucs

_METRICS = ("top1", "top3", "mrr")


class PyGODLocalization(_build.Entry):
    def evaluate(self, task):
        from agent_failure_localization import _rank_metrics

        view = views.localization_view(task)
        per_run = _build.method(self.library_method).fit_step_scores(view.runs)
        metrics = _rank_metrics(np.concatenate(per_run), view.groups, view.mistake_row)
        return dict(zip(_METRICS, (float(v) for v in metrics)))


class GraphADDetection(_build.Entry):
    """A ``post_detection`` entry scored by an unsupervised library detector: one fit over the
    corpus's typed graphs, then ROC-AUC of the run scores against the failure labels."""

    def evaluate(self, task):
        from sklearn.metrics import roc_auc_score

        view = views.detection_view(task)
        scores = _build.method(self.library_method).fit_score(view.graphs)
        return {"roc_auc": float(roc_auc_score(view.y, scores))}


class GSafeguardDetection(_build.Entry):
    """``g-safeguard (sup GNN)``: the library network inside CatchBench's cross-validation
    (3 seeds x 5 stratified folds), mean held-out ROC-AUC, 0.5 when no fold is usable."""

    def evaluate(self, task):
        from auditable.methods import get_method

        view = views.detection_view(task)
        graphs = get_method(self.library_method)().features(view.graphs)
        aucs = gsafeguard_cv_aucs(lambda fold_seed: _build.method(self.library_method, seed=fold_seed),
                                  graphs, view.y)
        return {"roc_auc": float(np.mean(aucs)) if aucs else 0.5}


class GoldPyGOD(_build.Entry):
    """``gold.GoldPyGOD``: ``scores`` is what the breakdowns read and ``evaluate`` ranks the
    injected step through CatchBench's tie-aware ``_scored``. The library builds each step graph
    from the injected step list and fits one DOMINANT over all of them."""

    def scores(self, task):
        view = views.gold_view(task)
        return _build.method(self.library_method).fit_step_scores(view.steps)

    def evaluate(self, task):
        from ..gold import _scored

        return _scored(views.as_task(views.gold_view(task)), self.scores(task))
