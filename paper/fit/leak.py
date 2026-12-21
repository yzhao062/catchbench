"""Leak checks for the visibility cut (``cbi.leak`` of the experiments, unchanged apart from imports).

Two checks, because a naive substring ban fails on real trace text (the word ``resolved`` occurs
hundreds of times inside SWE-Gym messages, ``test_result`` six times, ``source_file`` once):

1. ``forbidden_tokens``: field names and agent-model names that have ZERO natural occurrences in
   the raw messages of the board (``natural_hits`` measures this; the tests assert it). Any
   occurrence of one of these in a cut text is a leak.
2. ``check_traceability``: for names that do occur naturally, every event string must equal the
   message field it claims to come from (content, tool name, arguments, call id). A string that is
   not a verbatim message field, such as a serialized record or a ``meta`` value, fails here.

Call ids are not scanned for vendor format here; ``call_id_prefixes`` reports the id prefixes per
agent model so the coordinator can decide (the renderer must not print ids).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from paper.views.cut import Cut, _call_fields, _s

# Outcome and metadata field names. Those with natural hits in raw messages are listed apart.
OUTCOME_FIELD_NAMES = (
    "eval_result", "db_match", "reward_details", "is_correct", "model_path", "user_model_path",
    "finish_reason", "run_timestamp", "task_name", "benchmark_name", "sampling_params",
    "simulation_start_time", "agent_cost",
)
COLLIDING_FIELD_NAMES = ("resolved", "test_result", "source_file")


def forbidden_tokens(board) -> list[str]:
    """Strings that must never appear in a cut: outcome field names and agent-model names."""
    tokens = list(OUTCOME_FIELD_NAMES)
    if board.corpus == "taubench":
        for r in board.runs:
            for t in (r.agent_model,):
                if t and t not in tokens:
                    tokens.append(t)
        tokens += ["anthropic/", "openai/"]
    else:
        run_ids = sorted({r.key[0] for r in board.runs})
        tokens += run_ids + ["maxiter"]
        # the agent-model part of the run_id (for example gpt-4o-2024-08-06)
        for rid in run_ids:
            head = rid.split("_maxiter")[0]
            if head and head not in tokens:
                tokens.append(head)
    return tokens


def raw_text(messages) -> str:
    return json.dumps(messages, ensure_ascii=False)


def natural_hits(board, tokens=None) -> dict[str, int]:
    """Occurrences of each token in the raw messages of the whole board (not in any cut)."""
    tokens = list(tokens if tokens is not None else forbidden_tokens(board))
    hits = Counter()
    for r in board.runs:
        text = raw_text(r.messages)
        for t in tokens:
            hits[t] += text.count(t)
    return {t: hits[t] for t in tokens}


def find_leaks(cut: Cut, tokens) -> list[str]:
    text = cut.visible_text()
    return [t for t in tokens if t in text]


def check_traceability(cut: Cut, messages) -> list[str]:
    """Problems found: an event string that is not the verbatim message field it claims to be."""
    problems = []
    for e in cut.events:
        m = messages[e.msg]
        if not isinstance(m, dict):
            problems.append(f"msg {e.msg}: not a dict")
            continue
        if e.kind == "tool_call":
            calls = [tc for tc in (m.get("tool_calls") or []) if isinstance(tc, dict)]
            if e.part is None or e.part >= len(calls):
                problems.append(f"msg {e.msg}: tool_call part {e.part} out of range")
                continue
            name, args, cid = _call_fields(calls[e.part])
            if (e.name, e.text, e.call_id) != (name, args, cid):
                problems.append(f"msg {e.msg} part {e.part}: tool call fields differ")
            continue
        if e.text != _s(m.get("content")):
            problems.append(f"msg {e.msg} kind {e.kind}: text is not the message content")
        if e.kind == "tool_result":
            if (e.call_id or None) != (_s(m.get("tool_call_id")) or None):
                problems.append(f"msg {e.msg}: call id differs")
            if (e.name or None) != (_s(m.get("name")) or None):
                problems.append(f"msg {e.msg}: name differs")
    return problems


def call_id_prefixes(board, width: int = 5) -> dict[str, dict[str, int]]:
    """Leading ``width`` characters of every tool call id, counted per agent model (or run_id)."""
    out: dict[str, Counter] = defaultdict(Counter)
    for r in board.runs:
        who = r.agent_model or r.key[0]
        for m in r.messages:
            if not isinstance(m, dict):
                continue
            for tc in (m.get("tool_calls") or []):
                if isinstance(tc, dict) and tc.get("id"):
                    out[who][str(tc["id"])[:width]] += 1
    return {who: dict(c) for who, c in out.items()}
