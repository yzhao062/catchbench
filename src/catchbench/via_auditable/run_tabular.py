"""Run-level tabular detectors and the supervised step localizers through the library.

POST detection reads the corpus's typed graphs; LIVE streaming builds each prefix graph with
the library's ``build_graph`` from the raw steps, as ``LiveStreaming.setup`` does with GRADE's.
The GRADE-layer logistic regressions (``run.lr_*``) take their features from the library
detector's ``features`` and run inside GRADE's folds (``protocols.run_cv_auc``); ``run.random``
and ``run.pyod_*`` score the same graphs; the supervised step localizers read raw Who&When step
lists inside GRADE's grouped folds (``protocols.step_oof_scores``). Evaluation shells (the
ROC-AUC call, ``_rank_metrics``, the folds) stay CatchBench and GRADE code.
"""
from __future__ import annotations

import numpy as np

from . import _build, views
from .protocols import run_cv_auc, step_oof_scores

_LOCALIZATION_METRICS = ("top1", "top3", "mrr")


def _make(method_id: str):
    return lambda: _build.method(method_id)


def _prefix_graphs(runs, frac):
    from auditable.graph import build_graph

    from ..live import _prefix_steps  # the LIVE protocol's prefix rule

    return [build_graph(_prefix_steps(s, frac), dependency="explicit", shared_resource=False) for s in runs]


class DetectionLayer(_build.Entry):
    def evaluate(self, task):
        view = views.detection_view(task)
        make = _make(self.library_method)
        X = make().features(view.graphs)
        return {"roc_auc": float(run_cv_auc(make, X, view.y).mean())}


class StreamingLayer(_build.Entry):
    def auc_curve(self, task):
        view = views.streaming_view(task)
        make = _make(self.library_method)
        out = {}
        for p in view.prefixes:
            X = make().features(_prefix_graphs(view.runs, p))
            out[p] = float(run_cv_auc(make, X, view.y).mean())
        return out

    def evaluate(self, task):
        return {"prefix_auc": float(np.mean(list(self.auc_curve(task).values())))}


class DetectionRandom(_build.Entry):
    """``RandomDetection``: one RandomState(0), five sequential draws, mean ROC-AUC."""

    def evaluate(self, task):
        from sklearn.metrics import roc_auc_score

        view = views.detection_view(task)
        det = _build.method(self.library_method, random_state=np.random.RandomState(0))
        aucs = [roc_auc_score(view.y, det.fit_score(view.graphs)) for _ in range(5)]
        return {"roc_auc": float(np.mean(aucs))}


class DetectionPyOD(_build.Entry):
    """``PyODFlatten`` and the ``pyod_extra`` rows: fit over the whole batch, ROC-AUC of the
    training-time scores against the failure labels."""

    def evaluate(self, task):
        from sklearn.metrics import roc_auc_score

        view = views.detection_view(task)
        scores = _make(self.library_method)().fit_score(view.graphs)
        return {"roc_auc": float(roc_auc_score(view.y, scores))}


class StreamingRandom(_build.Entry):
    """``RandomLive``: a fresh RandomState(0) per prefix, five draws, mean ROC-AUC."""

    def auc_curve(self, task):
        from sklearn.metrics import roc_auc_score

        view = views.streaming_view(task)
        out = {}
        for p in view.prefixes:
            det = _build.method(self.library_method, random_state=np.random.RandomState(0))
            out[p] = float(np.mean([roc_auc_score(view.y, det.fit_score(view.runs)) for _ in range(5)]))
        return out

    def evaluate(self, task):
        return {"prefix_auc": float(np.mean(list(self.auc_curve(task).values())))}


class StreamingPyOD(_build.Entry):
    """``_PrefixECOD``: ECOD fit over the population of prefix graphs at each prefix."""

    def auc_curve(self, task):
        from sklearn.metrics import roc_auc_score

        view = views.streaming_view(task)
        out = {}
        for p in view.prefixes:
            scores = _make(self.library_method)().fit_score(_prefix_graphs(view.runs, p))
            out[p] = float(roc_auc_score(view.y, scores))
        return out

    def evaluate(self, task):
        return {"prefix_auc": float(np.mean(list(self.auc_curve(task).values())))}


class SeedLocalization(_build.Entry):
    """``post._SeedModel`` for the position and exec-rank rows: GRADE's grouped folds with the
    library model inside, metrics averaged over GRADE's seeds."""

    def evaluate(self, task):
        from agent_failure_localization import SEEDS, _rank_metrics

        view = views.localization_view(task)
        make = _make(self.library_method)
        per_seed = np.array([
            _rank_metrics(step_oof_scores(make, view.runs, view.mistakes, view.groups, s),
                          view.groups, view.mistake_row)
            for s in SEEDS])
        return dict(zip(_LOCALIZATION_METRICS, (float(v) for v in per_seed.mean(axis=0))))
