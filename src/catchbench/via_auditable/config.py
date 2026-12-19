"""PRE configuration audit through the library: the rule scanners and the held-out LLM judge.

Every ``pre_over_privilege`` row except the three that stay original (``flag_all``,
``flag_none``, ``oracle_privilege_diff``) is scored from library findings. The adapter reads the
configurations through ``views.pre_view``, builds an ``AgentConfig`` from each, takes the excess
set of the library's finding, and hands the flagged sets to CatchBench's own ``pre_score``. The
judge row replays the recorded judgments of the held-out cache through the library's ``needed``
mapping; a configuration absent from the cache abstains and leaves the denominator, as in the
original. This module imports neither GRADE nor NumPy.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from . import _build, views


def _shells(view):
    """The records ``pre_score`` reads (instance id and labels), built from the view alone."""
    return [SimpleNamespace(instance_id=c["instance_id"], labels=lab) for c, lab in zip(view.configs, view.labels)]


class RuleEntry(_build.Entry):
    """A ``pre_over_privilege`` row whose flagged sets are the excess sets of a library auditor."""

    def _method(self):
        return _build.method(self.library_method)

    @staticmethod
    def _flagged(configs, findings):
        return {c.instance_id: set(f.excess) for c, f in zip(configs, findings)}, None

    def evaluate(self, task):
        from auditable.featurize import AgentConfig

        from ..pre import pre_score

        view = views.pre_view(task)
        configs = [AgentConfig.from_view(c) for c in view.configs]
        flagged, evaluable = self._flagged(configs, self._method().audit_many(configs))
        return pre_score(flagged, _shells(view), evaluable)


class JudgeEntry(RuleEntry):
    """The held-out judge row: recorded judgments replayed by instance id. An abstaining finding
    (``flag is None``) is left out of ``evaluable``."""

    def __init__(self, original, library_method: str) -> None:
        super().__init__(original, library_method)
        self.cache_path = original.cache_path

    def _method(self):
        with open(self.cache_path, encoding="utf-8") as f:
            rows = json.load(f)
        return _build.method(self.library_method, needed=rows)

    @staticmethod
    def _flagged(configs, findings):
        flagged = {c.instance_id: set(f.excess) for c, f in zip(configs, findings) if f.flag is not None}
        return flagged, set(flagged)
