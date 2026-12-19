"""Extra unsupervised PyOD tabular baselines for the POST detection board.

Five additional shallow tabular anomaly detectors (IForest, KNN, LOF, COPOD, HBOS) following
the same contract as ``PyODFlatten`` in ``detection.py``: fit on the flat per-run feature matrix
(StandardScaler-normalized), score each run, and report ROC-AUC against the outcome label
(failure = 1, higher decision score = more anomalous).

Use ``pyod_extra_methods()`` to get the full list of instances in display order.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from catchbench import fold_injection as _fi


class _PyODExtra:
    """Shared scoring of the five extra PyOD detectors: fit over every run's standardized flat features
    (no labels), then the ROC-AUC of the training-time decision scores against failure = 1. Under an
    injected fold assignment (``catchbench.fold_injection``) the AUC is the within-fold AUC of the same
    scores, so every entrant of the board is scored alike."""

    supports = {"post_detection"}

    def _detector(self):
        raise NotImplementedError

    def score_matrix(self, task) -> np.ndarray:
        """Run scores, shape (1, n_runs), higher = more anomalous."""
        from sklearn.preprocessing import StandardScaler

        task.setup()
        features = StandardScaler().fit_transform(task.layers["flat"])
        detector = self._detector()
        detector.fit(features)
        return np.asarray(detector.decision_scores_, dtype=float)[None, :]

    def evaluate(self, task) -> Mapping[str, float]:
        return {"roc_auc": float(np.mean([_fi.run_auc(task.y, row) for row in self.score_matrix(task)]))}


class IForestDetection(_PyODExtra):
    """Isolation Forest (deterministic, random_state=0) on the flat per-run features."""

    method_id = "pyod-iforest"

    def _detector(self):
        from pyod.models.iforest import IForest
        return IForest(random_state=0)


class KNNDetection(_PyODExtra):
    """k-Nearest Neighbours (PyOD) on the flat per-run features."""

    method_id = "pyod-knn"

    def _detector(self):
        from pyod.models.knn import KNN
        return KNN()


class LOFDetection(_PyODExtra):
    """Local Outlier Factor (PyOD) on the flat per-run features."""

    method_id = "pyod-lof"

    def _detector(self):
        from pyod.models.lof import LOF
        return LOF()


class COPODDetection(_PyODExtra):
    """COPOD (Copula-Based Outlier Detection, PyOD) on the flat per-run features."""

    method_id = "pyod-copod"

    def _detector(self):
        from pyod.models.copod import COPOD
        return COPOD()


class HBOSDetection(_PyODExtra):
    """HBOS (Histogram-Based Outlier Score, PyOD) on the flat per-run features."""

    method_id = "pyod-hbos"

    def _detector(self):
        from pyod.models.hbos import HBOS
        return HBOS()



def pyod_extra_methods() -> list:
    """All five extra PyOD tabular baselines, in display order."""
    from .via_auditable import route

    return route("pyod_extra_methods", [
        IForestDetection(),
        KNNDetection(),
        LOFDetection(),
        COPODDetection(),
        HBOSDetection(),
    ])
