# Ported from cbi/cut.py of the paper's experiment code (not released) (the code that rendered the R3 requests).
# Kept verbatim except for the changes listed under 'Port changes' below.
# Port changes: imports only (``from cbi import POST`` -> ``from . import POST``).
"""The chronological visibility cut (plan section 3, Visibility).

The plan's wording, quoted:

    Walk each record in serialized order. Steps follow the board's ``to_steps`` (zero-based idx):
    on SWE-Gym, one decision step per assistant message plus one step per tool call; on tau-bench,
    one step per user, assistant, and tool message, so an assistant message stays whole with all
    its tool calls. The prefix at k keeps steps idx 0 to k - 1 and any zero-step content met
    before step idx k, and stops immediately before step idx k, inside an assistant message if
    that is where the boundary falls. Later content is never fetched by call ID. The system prompt
    is kept; the first public request (the SWE-Gym issue, the first tau-bench user message) is
    kept as it becomes available. Outcome columns (``resolved``, ``test_result``,
    ``eval_result``, ``meta``, reward fields) and agent-model names are never read into the text.

What this module returns: a ``Cut`` holding an ordered tuple of ``Event`` objects (role, kind,
text, step idx, source message index, tool name, call id). No truncation, no tool-output cap, and
no tokenization happens here; rendering is a later unit.

Boundary semantics (k is the number of steps visible, so the highest visible step idx is k - 1):

- SWE-Gym. An assistant message with c dict tool calls owns c + 1 consecutive step idx values: the
  decision (its text) first, then one per call in order. User, tool, and system messages are
  zero-step content, kept whenever the walk reaches them before step idx k. The results of an
  assistant message's calls are separate tool messages after the whole assistant message, so a
  cut inside the message (between its decision and its first call, or between sibling calls) shows
  none of that message's results. A cut exactly at an assistant message boundary (k equals the
  first idx of the next assistant message) keeps the previous message's results, then stops.
- tau-bench. Each user, assistant, and tool message is one step and an assistant message stays
  whole with its tool calls (an assistant tool request at step k - 1 leaves its tool message,
  step k, out). System messages are zero-step content.
- ``k=POST`` (the string ``"post"``, the same marker the manifest uses) returns the whole record: the
  POST view. ``None`` is rejected, because the manifest uses ``None`` for views that do not depend on k. A record with at most k steps also returns
  the whole record (``complete`` is True); the strict rule ``n_steps > k`` keeps those runs out
  of M1 at k.

``cut_messages(messages, corpus, k)`` takes only the serialized messages and the corpus name, so
a label, an outcome column, or an agent-model name cannot reach a cut.

Call ids are kept in ``Event.call_id`` and are not part of ``Event.text``. They are vendor
formatted (tau-bench ids from one agent family start with ``toolu_``), so a renderer must not
print them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from . import POST

SWEGYM = "swegym"
TAUBENCH = "taubench"
_TAU_STEP_ROLES = ("user", "assistant", "tool")


@dataclass(frozen=True)
class Event:
    role: str                 # system | user | assistant | tool
    kind: str                 # system | request | user | decision | tool_call | tool_result
    text: str                 # content, or the raw arguments string for a tool_call
    step: int | None          # GRADE to_steps idx; None for zero-step content
    msg: int                  # index of the source message in serialized order
    name: str | None = None   # tool name (tool_call, tool_result)
    call_id: str | None = None   # tool call id; never rendered
    part: int | None = None   # position of a tool_call inside its assistant message
    step_kind: str | None = None   # GRADE's kind ('decision' or 'tool_call') on the event that is the step


@dataclass(frozen=True)
class Cut:
    corpus: str
    k: int | str              # an int, or POST for the full trace
    events: tuple
    last_step: int            # highest step idx in the cut; -1 when no step is visible
    n_messages: int           # source messages touched, whole or in part
    partial: bool             # the boundary fell inside an assistant message (SWE-Gym)
    complete: bool            # the cut covers the whole record

    def steps(self) -> list[tuple[int, str]]:
        """(idx, GRADE kind) for every step in the cut, in order."""
        return [(e.step, e.step_kind) for e in self.events if e.step_kind is not None]

    def visible_text(self) -> str:
        """Every string an event carries, joined; what the leak checks scan."""
        parts = []
        for e in self.events:
            parts.append(e.text)
            if e.name:
                parts.append(e.name)
            if e.call_id:
                parts.append(e.call_id)
        return "\n".join(parts)


def _s(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _zero_step_event(m: dict, mi: int, first_user: bool) -> Event:
    role = str(m.get("role"))
    if role == "system":
        kind = "system"
    elif role == "user":
        kind = "request" if first_user else "user"
    elif role == "tool":
        kind = "tool_result"
    else:
        kind = role
    name = m.get("name") if role == "tool" else None
    call_id = m.get("tool_call_id") if role == "tool" else None
    return Event(role=role, kind=kind, text=_s(m.get("content")), step=None, msg=mi,
                 name=_s(name) if name else None, call_id=_s(call_id) if call_id else None)


def _call_fields(tc: dict) -> tuple[str, str, str | None]:
    fn = tc.get("function") or {}
    name = _s(fn.get("name") or tc.get("name"))
    args = _s(fn.get("arguments") if fn.get("arguments") is not None else tc.get("arguments"))
    cid = tc.get("id")
    return name, args, (_s(cid) if cid else None)


def _walk_swegym(messages, k):
    events: list[Event] = []
    idx = 0
    first_user_seen = False
    touched = 0
    for mi, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role != "assistant":
            first_user = role == "user" and not first_user_seen
            first_user_seen = first_user_seen or role == "user"
            events.append(_zero_step_event(m, mi, first_user))
            touched = mi + 1
            continue
        if k is not None and idx >= k:
            return events, touched, False, False
        events.append(Event(role="assistant", kind="decision", text=_s(m.get("content")), step=idx, msg=mi,
                            step_kind="decision"))
        touched = mi + 1
        calls = [tc for tc in (m.get("tool_calls") or []) if isinstance(tc, dict)]
        for j, tc in enumerate(calls):
            step = idx + 1 + j
            if k is not None and step >= k:
                return events, touched, True, False
            name, args, cid = _call_fields(tc)
            events.append(Event(role="assistant", kind="tool_call", text=args, step=step, msg=mi, name=name,
                                call_id=cid, part=j, step_kind="tool_call"))
        idx += 1 + len(calls)
    return events, touched, False, True


def _walk_tau(messages, k):
    events: list[Event] = []
    idx = 0
    first_user_seen = False
    touched = 0
    for mi, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in _TAU_STEP_ROLES:
            events.append(_zero_step_event(m, mi, False))
            touched = mi + 1
            continue
        if k is not None and idx >= k:
            return events, touched, False, False
        touched = mi + 1
        if role == "user":
            kind = "user" if first_user_seen else "request"
            first_user_seen = True
            events.append(Event(role="user", kind=kind, text=_s(m.get("content")), step=idx, msg=mi,
                                step_kind="decision"))
        elif role == "assistant":
            events.append(Event(role="assistant", kind="decision", text=_s(m.get("content")), step=idx, msg=mi,
                                step_kind="decision"))
            for j, tc in enumerate(tc for tc in (m.get("tool_calls") or []) if isinstance(tc, dict)):
                name, args, cid = _call_fields(tc)
                events.append(Event(role="assistant", kind="tool_call", text=args, step=idx, msg=mi, name=name,
                                    call_id=cid, part=j))
        else:
            name = m.get("name")
            cid = m.get("tool_call_id")
            events.append(Event(role="tool", kind="tool_result", text=_s(m.get("content")), step=idx, msg=mi,
                                name=_s(name) if name else None, call_id=_s(cid) if cid else None,
                                step_kind="tool_call"))
        idx += 1
    return events, touched, False, True


def cut_messages(messages, corpus: str, k: int | None) -> Cut:
    """The prefix of ``messages`` visible at step count ``k`` (``POST`` = the whole record)."""
    if k == POST:
        limit = None
    elif isinstance(k, int) and not isinstance(k, bool) and k >= 0:
        limit = k
    else:
        raise ValueError(f"k must be a non-negative int or {POST!r}, got {k!r}")
    if corpus == SWEGYM:
        events, touched, partial, complete = _walk_swegym(messages, limit)
    elif corpus == TAUBENCH:
        events, touched, partial, complete = _walk_tau(messages, limit)
    else:
        raise ValueError(f"unknown corpus {corpus!r}")
    steps = [e.step for e in events if e.step is not None]
    return Cut(corpus=corpus, k=k, events=tuple(events), last_step=max(steps) if steps else -1,
               n_messages=touched, partial=partial, complete=complete)


def cut_run(run, k: int | str) -> Cut:
    """``cut_messages`` for a board ``Run``; reads ``run.messages`` and ``run.corpus`` only."""
    return cut_messages(run.messages, run.corpus, k)
