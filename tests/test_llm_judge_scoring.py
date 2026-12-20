"""All-at-once judge scoring: a prediction that parses to nothing scores 0 on every metric.

``parse_prediction`` documents that a complete parsing failure is a miss. Its score vector is all
zeros, and ranking that vector by a stable descending sort would put the run's steps in their own
order, crediting the gold step by its position. These tests pin the documented behaviour, check
that the helper equals GRADE's ``_rank_metrics`` when no prediction is empty, and pin the two
published judges whose caches hold empty predictions.
"""
from __future__ import annotations

import numpy as np

from catchbench.llm_judge import (
    LLMJudgeLocalization,
    _is_empty_prediction,
    _judge_rank_metrics,
    _rank_metrics,
    _score_vector,
    load_cache,
    load_judge_runs,
    run_key,
)


def test_an_empty_prediction_scores_zero_even_when_the_gold_step_comes_first():
    # Run 0: empty prediction, gold step 0 (a stable sort of its all-zero vector would rank it 1).
    # Run 1: ranking [2, 1, 0], gold step 1 (rank 2).
    preds = [{"top": None, "ranking": []}, {"top": 2, "ranking": [2, 1, 0]}]
    chunks = [_score_vector(p, 3) for p in preds]
    groups = np.array([0, 0, 0, 1, 1, 1])
    mistake_row = {0: 0, 1: 4}
    empty = [_is_empty_prediction(p) for p in preds]
    assert empty == [True, False]
    top1, top3, mrr = _judge_rank_metrics(chunks, empty, groups, mistake_row)
    assert (top1, top3, mrr) == (0.0, 0.5, 0.25)
    # The pooled GRADE metric, which cannot see the parse failure, credits run 0 in full.
    assert tuple(_rank_metrics(np.concatenate(chunks), groups, mistake_row)) == (0.5, 1.0, 0.75)


def test_without_an_empty_prediction_the_metric_is_grade_rank_metrics():
    rng = np.random.default_rng(0)
    chunks, groups, mistake_row, start = [], [], {}, 0
    for run in range(40):
        n = int(rng.integers(3, 9))
        ranking = [int(i) for i in rng.permutation(n)[: int(rng.integers(1, n + 1))]]
        chunks.append(_score_vector({"top": ranking[0], "ranking": ranking}, n))
        groups += [run] * n
        mistake_row[run] = start + int(rng.integers(0, n))
        start += n
    groups = np.array(groups)
    got = _judge_rank_metrics(chunks, [False] * len(chunks), groups, mistake_row)
    want = _rank_metrics(np.concatenate(chunks), groups, mistake_row)
    assert np.allclose(got, want, rtol=0, atol=1e-12)


def test_the_published_empty_predictions_and_the_two_rows_they_change():
    runs = load_judge_runs()
    empties = {}
    for model in ("claude-opus-4.8", "deepseek-r1", "gemini", "gemma-3-12b", "gpt-5.4", "gpt-5.5",
                  "gpt-oss-20b", "llama-3.3-70b", "mistral-small", "nova-micro", "qwen3-32b"):
        preds = load_cache("all_at_once", model)["predictions"]
        empties[model] = sum(_is_empty_prediction(preds[run_key(r)]) for r in runs)
    assert {m: k for m, k in empties.items() if k} == {"gpt-oss-20b": 6, "mistral-small": 1}

    from catchbench.post import PostLocalization

    task = PostLocalization()
    task.setup()
    oss = LLMJudgeLocalization("all_at_once", "gpt-oss-20b").evaluate(task)
    assert round(oss["top1"] * 126) == 42 and round(oss["top3"] * 126) == 73
    assert abs(oss["mrr"] - 0.508682917611489) < 1e-12
    mistral = LLMJudgeLocalization("all_at_once", "mistral-small").evaluate(task)
    assert abs(mistral["mrr"] - 0.3615520282186949) < 1e-12
