"""LIVE online rules: ``online.*`` through CatchBench's own evaluation shells.

The stale-state entries keep ``live._OnlineDetector`` (run peak, clean-run FPR threshold) and the
streaming entry keeps ``live._OnlineScore`` (prefix rule, ROC-AUC); only the per-step score
function comes from the library, and it receives raw step lists. The shells see a stand-in task
built from the view (``views.as_task``), never the task itself.
"""
from __future__ import annotations

import numpy as np

from . import _build, views


class StaleDetector(_build.Entry):
    """A ``live_stale_state`` entry scored by a library online monitor."""

    def _det(self):
        from ..live import _OnlineDetector

        # online.random gets a fresh RandomState(0) per call, as RandomOnline._det does
        kw = {"random_state": np.random.RandomState(0)} if self.library_method == "online.random" else {}
        return _OnlineDetector(self.method_id, _build.method(self.library_method, **kw).step_alarm_scores)

    def detail(self, task):
        return self._det().detail(views.as_task(views.stale_view(task)))

    def evaluate(self, task):
        return self._det().evaluate(views.as_task(views.stale_view(task)))


class StreamingOnline(_build.Entry):
    """A ``live_streaming`` entry whose run score is the monitor's score after the prefix.
    ``_fn`` mirrors ``live._OnlineScore._fn``: the run score of one prefix."""

    def __init__(self, original, library_method: str) -> None:
        super().__init__(original, library_method)
        mon = _build.method(library_method)
        self._fn = lambda prefix: mon.prefix_score(prefix, len(prefix))

    def auc_curve(self, task):
        from ..live import _OnlineScore

        mon = _build.method(self.library_method)
        shell = _OnlineScore(self.method_id, lambda prefix: mon.prefix_score(prefix, len(prefix)))
        return shell.auc_curve(views.as_task(views.streaming_view(task)))

    def evaluate(self, task):
        return {"prefix_auc": float(np.mean(list(self.auc_curve(task).values())))}
