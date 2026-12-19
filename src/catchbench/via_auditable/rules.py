"""Structural step rules: the random streams, the blast baseline, the Gold rows, and the Gold
attribution statistics through the library.

POST localization keeps GRADE's ``_rank_metrics`` and Gold keeps CatchBench's tie-aware
``_scored`` / ``_ranks``; only the per-step score function comes from the library, and it
receives raw step lists. The Gold attribution rows score a per-run statistic from
``auditable.featurize``, which is not a method, so a small shim (``RunStatistic``) passes it
through ``_build.consume`` like a method's score.
"""
from __future__ import annotations

import numpy as np

from . import _build, views

_METRICS = ("top1", "top3", "mrr")


# --- POST localization -----------------------------------------------------------------------

class PostRandom(_build.Entry):
    """``post._SeedModel("random")``: per seed ``s`` one ``RandomState(s)`` stream over the
    pooled steps. The library draws it run by run, which is the same stream."""

    def evaluate(self, task):
        from agent_failure_localization import SEEDS, _rank_metrics

        view = views.localization_view(task)
        per_seed = []
        for s in SEEDS:
            rule = _build.method(self.library_method, random_state=np.random.RandomState(s))
            scores = np.concatenate([rule.step_scores(run) for run in view.runs])
            per_seed.append(_rank_metrics(scores, view.groups, view.mistake_row))
        mean = np.array(per_seed).mean(axis=0)
        return dict(zip(_METRICS, (float(v) for v in mean)))


class PostBlast(_build.Entry):
    def evaluate(self, task):
        from agent_failure_localization import _rank_metrics

        view = views.localization_view(task)
        rule = _build.method(self.library_method)
        scores = np.concatenate([rule.step_scores(run) for run in view.runs])
        metrics = _rank_metrics(scores, view.groups, view.mistake_row)
        return dict(zip(_METRICS, (float(v) for v in metrics)))


# --- Gold localization -----------------------------------------------------------------------

class GoldRule(_build.Entry):
    """A ``gold._ScoreMethod`` row: ``scores(task)`` is what the breakdowns read, and
    ``evaluate`` ranks the injected step through CatchBench's tie-aware ``_scored``."""

    def scores(self, task):
        view = views.gold_view(task)
        rule = _build.method(self.library_method)
        return [np.asarray(rule.step_scores(steps)) for steps in view.steps]

    def evaluate(self, task):
        from ..gold import _scored

        return _scored(views.as_task(views.gold_view(task)), self.scores(task))


class GoldRandom(_build.Entry):
    """``gold.GoldRandom``: ``scores`` is one ``RandomState(0)`` stream over the runs and
    ``evaluate`` averages 50 seeds; the breakdowns skip this row."""

    def scores(self, task):
        view = views.gold_view(task)
        rule = _build.method(self.library_method, random_state=np.random.RandomState(0))
        return [rule.step_scores(steps) for steps in view.steps]

    def evaluate(self, task):
        from ..gold import _kind_summary, _ranks

        view = views.gold_view(task)
        groups = sorted(set(view.groups.tolist()))
        rows = []
        for seed in range(50):
            rule = _build.method(self.library_method, random_state=np.random.RandomState(seed))
            draw = [rule.step_scores(steps) for steps in view.steps]
            rows.append(_kind_summary(_ranks(views.as_task(view), draw), groups))
        mean = np.mean(rows, axis=0)
        return dict(zip(_METRICS, (float(v) for v in mean)))


# --- Gold attribution ------------------------------------------------------------------------

class RunStatistic:
    """A per-run statistic from ``auditable.featurize`` behind a scoring entry point."""

    def __init__(self, name: str) -> None:
        self.name = name

    def decision_function(self, steps):
        from auditable import featurize

        return getattr(featurize, self.name)(steps)


class AttribStat(_build.Entry):
    """A ``gold._AttribScore`` row. ``_fn`` stays: ``gold_attribution_robustness`` calls it on
    each run."""

    def __init__(self, original, library_method: str) -> None:
        super().__init__(original, library_method)
        scorer = _build.consume(RunStatistic(library_method.split(".", 1)[1]))
        self._fn = lambda steps: float(scorer.decision_function(steps))

    def evaluate(self, task):
        from sklearn.metrics import roc_auc_score

        view = views.attribution_view(task)
        scores = np.array([self._fn(s) for s in view.runs])
        return {"roc_auc": float(roc_auc_score(view.y, scores))}
