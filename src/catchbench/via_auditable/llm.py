"""LLM-judge step localization (the Who&When protocols) through the library.

Every protocol runs through the library's own driver, prompts and parser, and every run is
replayed from the committed cache, which keeps the board free of API calls. All-at-once
replays each recorded reply: the library builds the prompt, a fixed-response backend returns
the reply the cache recorded for that run, and the library parses it and scores the steps. The
single-step protocols record a log with one line per query, holding the prefix examined
(step-by-step) or the half chosen (binary search) and the reply cut to 120 characters, so the
full replies are not available; their replay feeds the library driver, query by query, a reply
that states the decision the log recorded.

The replay is checked on every run as it is scored, and a mismatch raises: the library's parse
of an all-at-once reply must give the recorded step and ranking, and a single-step driver must
make the recorded number of queries, write the recorded log headers and name the recorded step.
The check reads the library object before ``_build.consume``, so the consumption tests can alter
the scores the board reads without tripping it. The cache rules are the original ones: a missing
cache raises ``FileNotFoundError`` and a partial, stale or malformed one raises ``ValueError``
(``LLMJudgeLocalization._cache_errors``).
"""
from __future__ import annotations

import re

import numpy as np

from . import _build, views

_METRICS = ("top1", "top3", "mrr")

_SBS_LINE = re.compile(r"(?m)^\[0\.\.(\d+)\] ")
_BS_LINE = re.compile(r"(?m)^\[(\d+)-(\d+) mid(\d+)\] (FIRST|SECOND) :: ")


def _headers(method: str, log: str):
    """The per-query header of a protocol log: the prefix for step-by-step, the interval,
    midpoint and decision for binary search."""
    if method == "step_by_step":
        return [int(m.group(1)) for m in _SBS_LINE.finditer(log)]
    return [(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)) for m in _BS_LINE.finditer(log)]


def _decision_replies(method: str, rec: dict):
    """Replies that state, query by query, the decisions a recorded single-step log holds.

    Step-by-step stopped at its last logged prefix (or ran to the end and defaulted to the last
    step), so every earlier reply named no step and the last one names the recorded step. Binary
    search logged FIRST or SECOND per query. A log whose headers are not one consecutive query
    sequence raises: it cannot be replayed faithfully."""
    headers = _headers(method, rec["raw"])
    if method == "step_by_step":
        if not headers or headers != list(range(len(headers))) or rec["top"] > headers[-1]:
            raise ValueError("step-by-step log is not a consecutive prefix sequence ending at the named step")
        return ["VERDICT: NO"] * (len(headers) - 1) + [f"VERDICT: {rec['top']}"], headers
    return [f"VERDICT: {h[3]}" for h in headers], headers


class LLMJudge(_build.Entry):
    """An ``LLMJudgeLocalization`` row scored by the library judge of the same protocol."""

    def __init__(self, original, library_method: str) -> None:
        super().__init__(original, library_method)
        self.method = original.method
        self.model = original.model

    def _recorded(self, task):
        """The cache's predictions in ``PostLocalization`` run order, after the original checks."""
        from ..llm_judge import load_cache, load_judge_runs, run_key

        task.setup()
        cache = load_cache(self.method, self.model)
        if cache is None:
            raise FileNotFoundError(f"no LLM-judge cache for {self.method}/{self.model}; "
                                    "run regenerate_cache first (opt-in, needs a backend)")
        errors = self.original._cache_errors(cache)
        if errors:
            raise ValueError(f"unscoreable LLM-judge cache for {self.method}/{self.model}: " + "; ".join(errors))
        preds = cache["predictions"]
        return [preds[run_key(r)] for r in load_judge_runs()]

    def _mismatch(self, i: int, what: str, library, recorded) -> ValueError:
        return ValueError(f"{self.method_id}: run {i}: the library replay gives {what} {library!r}, "
                          f"the cache records {recorded!r}")

    def evaluate(self, task):
        from auditable.llm import FixedResponseBackend
        from auditable.methods import get_method

        recorded = self._recorded(task)
        view = views.localization_view(task, texts=True)
        cls = get_method(self.library_method)
        # One judge (and so one in-memory cache) per run: the library keys predictions by input
        # content, and Who&When holds two pairs of runs with identical steps and text whose recorded
        # answers (and, for one pair, gold steps) differ.
        if self.method == "all_at_once":
            from ..llm_judge import _judge_rank_metrics

            chunks, empty = [], []
            for i, (run, rec) in enumerate(zip(view.runs, recorded)):
                judge = cls(backend=FixedResponseBackend([rec["raw"]]), model=self.model)
                pred = judge.predict(run)
                if pred["top"] != rec["top"]:
                    raise self._mismatch(i, "top", pred["top"], rec["top"])
                if list(pred["ranking"]) != list(rec["ranking"]):
                    raise self._mismatch(i, "ranking", pred["ranking"], rec["ranking"])
                chunks.append(_build.consume(judge).step_scores(run))  # served from the judge's cache
                empty.append(pred["top"] is None and not list(pred["ranking"]))  # parse failure: scores 0
            metrics = _judge_rank_metrics(chunks, empty, view.groups, view.mistake_row)
            return dict(zip(_METRICS, (float(v) for v in metrics)))
        hits = []
        for i, (run, rec, mistake) in enumerate(zip(view.runs, recorded, view.mistakes)):
            replies, headers = _decision_replies(self.method, rec)
            backend = FixedResponseBackend(replies)
            judge = cls(backend=backend, model=self.model)
            pred = judge.predict(run)
            if len(backend.prompts) != len(replies):
                raise self._mismatch(i, "query count", len(backend.prompts), len(replies))
            if _headers(self.method, pred["raw"]) != headers:
                raise self._mismatch(i, "log headers", _headers(self.method, pred["raw"]), headers)
            if pred["top"] != rec["top"]:
                raise self._mismatch(i, "step", pred["top"], rec["top"])
            hits.append(float(_build.consume(judge).predict_step(run) == mistake))
        # One named step, so Top-1, Top-3 and MRR all equal the hit rate (as in the original).
        hit = float(np.mean(hits))
        return dict(zip(_METRICS, (hit, hit, hit)))
