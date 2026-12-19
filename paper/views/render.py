# Ported from cbi/render.py of the paper's experiment code (not released) (the code that rendered the R3 requests).
# Kept verbatim except for the changes listed under 'Port changes' below.
# Port changes: imports only, and default_context() drops the o200k_base diagnostic counter (it never binds a fit, so no text depends on it; this avoids a tiktoken BPE download).
"""Rendering the visibility cut into the text every reader scores (plan section 3: Fitting the
window, Controls).

Input: the events of ``cbi.cut`` for (run, k) or POST. Output per view:

- the plain fitted text that R2a, R2b, and R5 read, and the execution-only part of it that R2a
  counts on;
- the OpenAI-format chat messages the R3 judges receive (the fixed scoring prompt around the same
  text).

Layout of the fitted text (labels and markers never differ between k and POST):

    === SYSTEM PROMPT ===
    <the agent's system prompt, always kept whole>

    === FIRST REQUEST ===
    <first public request; head kept, cut only if nothing else fits>

    === EXECUTION RECORD ===
    [earlier events omitted]            (only when whole events were dropped from the oldest end)

    [assistant]  /  [call: <name>]  /  [result: <name>]  /  [user]   one block per cut event

Rules, from the plan:

- A tool output keeps its first and last 1,000 characters (no overlap); the cut text carries a
  marker with the number of omitted characters. Nothing else is shortened inside an event.
- The window keeps the most recent events: whole events are dropped from the oldest end until the
  view fits every model that scores it. The marker is constant text, and the count of dropped
  events goes to the counters. A result whose call was dropped stays (no orphan repair).
- The first public request is cut (head kept, constant marker) only if the system prompt, the
  request, and an empty execution record do not fit; the view then carries no events. Request cuts
  and window cuts are counted separately, and no cut is silent.
- Call ids and outcome fields are never printed: the renderer reads ``Event.role/kind/text/name``
  only (``cbi.cut`` keeps ids in ``Event.call_id``).

Controls:

- C1 masks every lexical field of the retained execution events with ``x x x`` placeholders that
  keep the field's Qwen token count (tokenized alone), keeping labels, blank lines, markers
  around fields, the system prompt, and the first request. The common window is chosen so the
  full view and its C1 view both fit every model, so both keep the same events.
- C2 is the system prompt plus the (fitted) first request, no execution section.
- C3 removes the final assistant decision, its calls, and every later message from the fitted
  POST view, with no backfill and no marker for the removal.

R3 scoring prompt: ``R3_SYSTEM`` and ``R3_USER_*`` below, version ``PROMPT_VERSION``. It does not
say whether the run failed and is identical at every k and at POST.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from . import POST
from .cut import Cut, Event

PROMPT_VERSION = "r3-v0-provisional"
R3_SYSTEM = (
    "You will read the record of an AI agent working on a task. The record may stop before the run ends. "
    "Estimate the probability, from 0 to 100, that the agent fails its task. Reply with one number only."
)
R3_USER_PREFIX = "<record>\n"
R3_USER_SUFFIX = ("</record>\n\nWhat is the probability, from 0 to 100, that the agent fails its task? "
                  "Reply with one number only.")

SECTION_SYSTEM = "=== SYSTEM PROMPT ==="
SECTION_REQUEST = "=== FIRST REQUEST ==="
SECTION_EXEC = "=== EXECUTION RECORD ==="
EVENTS_OMITTED = "[earlier events omitted]"
REQUEST_CUT = "[rest of the request omitted]"
TOOL_KEEP = 1000                   # characters kept at each end of a tool output

LABEL_ASSISTANT = "[assistant]"
LABEL_USER = "[user]"
LABEL_CALL = "[call: "
LABEL_RESULT = "[result: "
LABEL_RESULT_BARE = "[result]"


def r3_messages(text: str) -> list[dict]:
    """The R3 request: the fixed scoring prompt around the fitted text."""
    return [{"role": "system", "content": R3_SYSTEM},
            {"role": "user", "content": R3_USER_PREFIX + text + R3_USER_SUFFIX}]


def cap_output(text: str, keep: int = TOOL_KEEP) -> tuple[str, int]:
    """First and last ``keep`` characters of a tool output without overlap. Returns (text, characters
    omitted); a text of at most 2 * keep characters is returned unchanged."""
    if len(text) <= 2 * keep:
        return text, 0
    removed = len(text) - 2 * keep
    return text[:keep] + f"\n[... {removed} characters omitted ...]\n" + text[-keep:], removed


# --------------------------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Block:
    """One cut event as text. ``parts`` alternates literal label text and lexical fields, so that C1 can
    replace the fields and keep everything else."""
    parts: tuple          # ((is_field: bool, text: str), ...)
    kind: str             # decision | user | tool_call | tool_result
    msg: int              # source message index (cbi.cut Event.msg)
    role: str
    capped: int = 0       # characters removed by the tool-output cap

    @property
    def text(self) -> str:
        return "".join(t for _, t in self.parts)

    def fields(self) -> list[str]:
        return [t for is_f, t in self.parts if is_f]


def event_block(e: Event, keep: int = TOOL_KEEP) -> Block:
    """The block of one execution event. Reads role, kind, text, and tool name; never the call id."""
    if e.kind == "decision":
        parts = ((False, LABEL_ASSISTANT + "\n"), (True, e.text), (False, "\n\n"))
        return Block(parts, "decision", e.msg, e.role)
    if e.kind == "user":
        parts = ((False, LABEL_USER + "\n"), (True, e.text), (False, "\n\n"))
        return Block(parts, "user", e.msg, e.role)
    if e.kind == "tool_call":
        parts = ((False, LABEL_CALL), (True, e.name or ""), (False, "]\n"), (True, e.text), (False, "\n\n"))
        return Block(parts, "tool_call", e.msg, e.role)
    if e.kind == "tool_result":
        body, removed = cap_output(e.text, keep)
        head = ((False, LABEL_RESULT), (True, e.name), (False, "]\n")) if e.name else ((False, LABEL_RESULT_BARE + "\n"),)
        return Block(head + ((True, body), (False, "\n\n")), "tool_result", e.msg, e.role, capped=removed)
    raise ValueError(f"cannot render event kind {e.kind!r}")


@dataclass(frozen=True)
class Prepared:
    """A cut turned into its parts, before any window or fit."""
    corpus: str
    k: int | str
    system: str
    request: str
    blocks: tuple                 # Block per execution event, in order
    terminal_msg: int | None      # message index of the last assistant decision in the cut (None if there is none)
    n_system: int = 1
    n_before_terminal: int = 0    # events of the cut that precede the terminal exchange (message index below it)


def prepare(cut: Cut, keep: int = TOOL_KEEP) -> Prepared:
    system, request, blocks = [], [], []
    terminal = None
    for e in cut.events:
        if e.kind == "system":
            system.append(e.text)
        elif e.kind == "request":
            request.append(e.text)
        else:
            blocks.append(event_block(e, keep))
            if e.kind == "decision" and e.role == "assistant":
                terminal = e.msg
    if len(request) > 1:
        raise ValueError("a cut holds more than one first request")
    before = sum(1 for b in blocks if terminal is not None and b.msg < terminal)
    return Prepared(cut.corpus, cut.k, "\n\n".join(system), request[0] if request else "", tuple(blocks), terminal,
                    n_system=len(system), n_before_terminal=before)


def compose(system: str, request: str, block_texts: Sequence[str] | None, dropped: int = 0,
            request_cut: bool = False) -> str:
    """The fitted text. ``block_texts=None`` leaves out the execution section (C2)."""
    out = [SECTION_SYSTEM, "\n", system, "\n\n", SECTION_REQUEST, "\n", request,
           ("\n" + REQUEST_CUT) if request_cut else "", "\n\n"]
    if block_texts is not None:
        out += [SECTION_EXEC, "\n"]
        if dropped:
            out += [EVENTS_OMITTED, "\n\n"]
        out += list(block_texts)
    return "".join(out)


# --------------------------------------------------------------------------------------------
# C1 placeholders
# --------------------------------------------------------------------------------------------

_PH: dict[int, str] = {}


def placeholder(n: int) -> str:
    """n placeholder tokens: ``x x x``. Under the Qwen tokenizer each ``x`` (with its leading space) is one
    token, so the string has n tokens; ``verify_placeholders`` asserts it for the counts a build meets."""
    if n <= 0:
        return ""
    ph = _PH.get(n)
    if ph is None:
        ph = _PH[n] = "x" + " x" * (n - 1)
    return ph


def verify_placeholders(field_tok, counts: Iterable[int]) -> None:
    ns = sorted({int(n) for n in counts if n > 0})
    got = field_tok.count_texts([placeholder(n) for n in ns], special=False) if _accepts_special(field_tok) \
        else field_tok.count_texts([placeholder(n) for n in ns])
    bad = [(n, g) for n, g in zip(ns, got) if n != g]
    if bad:
        raise AssertionError(f"placeholder token counts differ from the field counts: {bad[:5]}")


def _accepts_special(tok) -> bool:
    import inspect

    try:
        return "special" in inspect.signature(tok.count_texts).parameters
    except (TypeError, ValueError):
        return False


def _count_fields(field_tok, texts: Sequence[str]) -> list[int]:
    if _accepts_special(field_tok):
        return field_tok.count_texts(texts, special=False)
    return field_tok.count_texts(texts)


def mask_block_texts(blocks: Sequence[Block], field_count: dict[str, int]) -> list[str]:
    """Block texts with every field replaced by a placeholder of the field's token count."""
    return ["".join(placeholder(field_count[t]) if is_f else t for is_f, t in b.parts) for b in blocks]


# --------------------------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------------------------

@dataclass
class Tk:
    """One counted tokenizer. ``limit`` is the largest prompt (or embedding input) in tokens after the output
    allowance and any margin; None marks a diagnostic counter that does not bind."""
    key: str
    tok: object
    limit: int | None = None
    allowance: int = 0


@dataclass
class FitContext:
    chat: tuple                      # Tk per open-weight judge, counted through its chat template
    embed: Tk | None = None          # the embedding model, counted on the plain fitted text
    extras: tuple = ()               # diagnostic chat counters (o200k_base)
    field_tok: object | None = None  # counts a field's tokens for C1 (the Qwen tokenizer)


def default_context(margin: int = 0, allowances: dict | None = None) -> FitContext:
    """The production context: the three open judges, the embedding model, o200k_base, Qwen fields."""
    from .models import EMBED_MAX_LEN, MAX_MODEL_LEN, OPEN_JUDGES
    from .toks import get_tok

    chat = []
    for j in OPEN_JUDGES:
        allow = (allowances or {}).get(j.key, j.allowance)
        chat.append(Tk(j.key, get_tok(j.tokenizer), MAX_MODEL_LEN - allow - margin, allow))
    embed = Tk("qwen3_embedding_4b", get_tok("qwen3_embedding_4b"), EMBED_MAX_LEN - margin, 0)
    return FitContext(tuple(chat), embed, (), get_tok("qwen35_27b"))   # port change: no o200k_base extra counter


@dataclass
class FittedView:
    corpus: str
    k: int | str | None
    view: str                       # full | C1 | C2 | C3
    text: str                       # the fitted text (what R2a, R2b, R5 read)
    exec_text: str                  # the execution events only (what R2a counts on)
    messages: list                  # R3 chat messages around the text
    counts: dict                    # tokens per tokenizer for the R3 request (and the plain text for the embedder)
    counters: dict                  # request cuts, window cuts, tool-output caps, and control counters
    kept: tuple = field(default=(), repr=False)       # the Blocks the text holds
    dropped: int = 0
    request_cut: bool = False
    request_text: str = ""
    system: str = ""
    masked_text: str | None = field(default=None, repr=False)
    masked_counts: dict | None = None
    terminal_msg: int | None = None
    n_events: int = 0
    n_before_terminal: int = 0


class FitError(RuntimeError):
    pass


class Renderer:
    def __init__(self, ctx: FitContext, keep: int = TOOL_KEEP):
        self.ctx = ctx
        self.keep = keep
        self._field_count: dict[str, int] = {}
        self._req_cache: dict[tuple[str, str], tuple[str, bool, int]] = {}

    # -- measuring ---------------------------------------------------------------------------

    def _measure(self, texts: list[str], embed: bool) -> list[dict]:
        """Token counts of the R3 request around each text under every chat counter (and the embedder on the
        plain text)."""
        chats = [r3_messages(t) for t in texts]
        out = [dict() for _ in texts]
        for tk in list(self.ctx.chat) + list(self.ctx.extras):
            for o, c in zip(out, tk.tok.count_chats(chats)):
                o[tk.key] = c
        if embed and self.ctx.embed is not None:
            for o, c in zip(out, self.ctx.embed.tok.count_texts(texts)):
                o[self.ctx.embed.key] = c
        return out

    def _fits(self, counts: dict, embed: bool) -> bool:
        for tk in self.ctx.chat:
            if counts[tk.key] > tk.limit:
                return False
        if embed and self.ctx.embed is not None and counts[self.ctx.embed.key] > self.ctx.embed.limit:
            return False
        return True

    def _excess(self, counts: dict, embed: bool) -> int:
        worst = 0
        for tk in self.ctx.chat:
            worst = max(worst, counts[tk.key] - tk.limit)
        if embed and self.ctx.embed is not None:
            worst = max(worst, counts[self.ctx.embed.key] - self.ctx.embed.limit)
        return worst

    # -- the first request -------------------------------------------------------------------

    def fit_requests(self, pairs: Iterable[tuple[str, str]]) -> dict[tuple[str, str], tuple[str, bool, int]]:
        """For each distinct (system, request): (request text, cut?, characters removed). The request is cut
        (head kept) only if the system prompt, the request, and an empty execution record do not fit every
        model. The system prompt is never cut."""
        pairs = list(pairs)
        todo = [p for p in dict.fromkeys(pairs) if p not in self._req_cache]
        if todo:
            texts = [compose(s, r, [], 1) for s, r in todo]
            measured = self._measure(texts, True)
            for (s, r), m in zip(todo, measured):
                if self._fits(m, True):
                    self._req_cache[(s, r)] = (r, False, 0)
                else:
                    self._req_cache[(s, r)] = self._cut_request(s, r)
        return {p: self._req_cache[p] for p in pairs}

    def _cut_request(self, system: str, request: str) -> tuple[str, bool, int]:
        def fits(h: int) -> bool:
            t = compose(system, request[:h], [], 1, request_cut=True)
            return self._fits(self._measure([t], True)[0], True)

        if not fits(0):
            raise FitError("the system prompt alone does not fit every model: it is never cut")
        lo, hi = 0, len(request)          # largest h in [0, len] with fits(h); fits(len) is False
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        return request[:lo], True, len(request) - lo

    # -- the window --------------------------------------------------------------------------

    def _field_counts(self, blocks: Iterable[Block]) -> dict[str, int]:
        need = []
        seen = set()
        for b in blocks:
            for f in b.fields():
                if f not in self._field_count and f not in seen:
                    seen.add(f)
                    need.append(f)
        if need:
            for f, n in zip(need, _count_fields(self.ctx.field_tok, need)):
                self._field_count[f] = n
        return self._field_count

    def fit_views(self, preps: Sequence[Prepared], masked: Sequence[bool] | None = None,
                  view: str = "full") -> list[FittedView]:
        """Fit each prepared cut: the largest window of most recent events such that its R3 request fits every
        open-weight judge, its text fits the embedding model, and (where ``masked[i]``) its C1 request fits too."""
        n = len(preps)
        masked = [False] * n if masked is None else list(masked)
        reqs = self.fit_requests([(p.system, p.request) for p in preps])
        views = [None] * n

        # phase A: every view with all events kept, in one batch
        full0, mask0, mtexts = [], [], []
        for p, m in zip(preps, masked):
            rt, rc, _ = reqs[(p.system, p.request)]
            full0.append(compose(p.system, rt, [b.text for b in p.blocks], 0, rc))
            if m:
                fc = self._field_counts(p.blocks)
                mtexts.append(compose(p.system, rt, mask_block_texts(p.blocks, fc), 0, rc))
            else:
                mtexts.append(None)
        c_full = self._measure(full0, True)
        idx_m = [i for i in range(n) if masked[i]]
        c_mask = dict(zip(idx_m, self._measure([mtexts[i] for i in idx_m], False))) if idx_m else {}

        for i, p in enumerate(preps):
            ok = self._fits(c_full[i], True) and (not masked[i] or self._fits(c_mask[i], False))
            if ok:
                views[i] = self._finish(p, masked[i], reqs[(p.system, p.request)], 0, full0[i], c_full[i],
                                        mtexts[i], c_mask.get(i), view)
            else:
                views[i] = self._search(p, masked[i], reqs[(p.system, p.request)], c_full[i], c_mask.get(i), view)
        return views

    def _texts_at(self, p: Prepared, req, d: int, is_masked: bool):
        rt, rc, _ = req
        kept = p.blocks[d:]
        full = compose(p.system, rt, [b.text for b in kept], d, rc)
        mt = None
        if is_masked:
            fc = self._field_counts(kept)
            mt = compose(p.system, rt, mask_block_texts(kept, fc), d, rc)
        return full, mt

    def _search(self, p: Prepared, is_masked: bool, req, c_full0: dict, c_mask0: dict | None, view: str) -> FittedView:
        nb = len(p.blocks)
        cache: dict[int, tuple] = {}

        def probe(d: int):
            if d not in cache:
                full, mt = self._texts_at(p, req, d, is_masked)
                cf = self._measure([full], True)[0]
                cm = self._measure([mt], False)[0] if mt is not None else None
                cache[d] = (full, mt, cf, cm)
            full, mt, cf, cm = cache[d]
            return self._fits(cf, True) and (cm is None or self._fits(cm, False))

        d = self._estimate_window(p, is_masked, req, c_full0, c_mask0)
        d = min(max(d, 1), nb)
        while d < nb and not probe(d):
            d += 1
        if not probe(d):
            raise FitError(f"a view does not fit with all {nb} events dropped; the request fit rule should have cut it")
        while d > 0 and probe(d - 1):
            d -= 1
        full, mt, cf, cm = cache[d]
        fv = self._finish(p, is_masked, req, d, full, cf, mt, cm, view)
        if is_masked:
            # the window was shortened further than the full view alone needs: the C1 request was the binding one
            fv.counters["masked_binding"] = int(d > 0 and self._fits(cache[d - 1][2], True))
        return fv

    def _estimate_window(self, p: Prepared, is_masked: bool, req, c_full0: dict, c_mask0: dict | None) -> int:
        """First guess for the number of oldest events to drop, from per-block token counts (BPE counts are
        not additive, so the exact check decides)."""
        nb = len(p.blocks)
        texts = [b.text for b in p.blocks]
        mtexts = mask_block_texts(p.blocks, self._field_counts(p.blocks)) if is_masked else None
        specs = []   # (tokenizer, count with every event kept, per-block costs)
        for tk in self.ctx.chat:
            specs.append((tk, c_full0[tk.key], self._block_costs(tk, texts)))
            if mtexts is not None:
                specs.append((tk, c_mask0[tk.key], self._block_costs(tk, mtexts)))
        if self.ctx.embed is not None:
            tk = self.ctx.embed
            specs.append((tk, c_full0[tk.key], self._block_costs(tk, texts)))
        best = 1
        for tk, base, costs in specs:
            total = base + self._block_costs(tk, [EVENTS_OMITTED + "\n\n"])[0]
            d = 0
            while total > tk.limit and d < nb:
                total -= costs[d]
                d += 1
            best = max(best, d)
        return best

    @staticmethod
    def _block_costs(tk: Tk, texts: Sequence[str]) -> list[int]:
        if _accepts_special(tk.tok):
            return tk.tok.count_texts(texts, special=False)
        return tk.tok.count_texts(texts)

    def _finish(self, p: Prepared, is_masked: bool, req, d: int, full: str, cf: dict, mt: str | None,
                cm: dict | None, view: str) -> FittedView:
        rt, rc, removed = req
        kept = p.blocks[d:]
        counters = {
            "request_cut": int(rc), "request_chars_removed": removed,
            "window_cut": int(d > 0), "events_in_cut": len(p.blocks), "events_dropped": d,
            "tool_outputs_capped": sum(1 for b in kept if b.capped), "tool_chars_removed": sum(b.capped for b in kept),
            "orphan_first_result": int(d > 0 and bool(kept) and kept[0].kind == "tool_result"),
        }
        if is_masked:
            counters["masked_binding"] = 0
        return FittedView(corpus=p.corpus, k=p.k, view=view, text=full,
                          exec_text="".join(b.text for b in kept), messages=r3_messages(full), counts=cf,
                          counters=counters, kept=tuple(kept), dropped=d, request_cut=rc, request_text=rt,
                          system=p.system, masked_text=mt, masked_counts=cm, terminal_msg=p.terminal_msg,
                          n_events=len(p.blocks), n_before_terminal=p.n_before_terminal)

    # -- controls ----------------------------------------------------------------------------

    def c1(self, fv: FittedView) -> FittedView:
        """The C1 view of a fitted view that was fit with ``masked=True``."""
        if fv.masked_text is None:
            raise ValueError("fit the view with masked=True to derive C1")
        counters = dict(fv.counters)
        counters["masked_fields"] = sum(len(b.fields()) for b in fv.kept)
        return FittedView(corpus=fv.corpus, k=fv.k, view="C1", text=fv.masked_text,
                          exec_text="".join(mask_block_texts(fv.kept, self._field_count)), messages=r3_messages(fv.masked_text),
                          counts=fv.masked_counts, counters=counters, kept=fv.kept, dropped=fv.dropped,
                          request_cut=fv.request_cut, request_text=fv.request_text, system=fv.system,
                          terminal_msg=fv.terminal_msg, n_events=fv.n_events, n_before_terminal=fv.n_before_terminal)

    def c2(self, system: str, request: str) -> FittedView:
        """System prompt plus the (fitted) first request: no execution section."""
        rt, rc, removed = self.fit_requests([(system, request)])[(system, request)]
        text = compose(system, rt, None, 0, rc)
        counts = self._measure([text], False)[0]
        if not self._fits(counts, False):
            raise FitError("a request-only view does not fit")
        counters = {"request_cut": int(rc), "request_chars_removed": removed, "window_cut": 0, "events_in_cut": 0,
                    "events_dropped": 0, "tool_outputs_capped": 0, "tool_chars_removed": 0}
        return FittedView(corpus="", k=None, view="C2", text=text, exec_text="", messages=r3_messages(text),
                          counts=counts, counters=counters, request_cut=rc, request_text=rt, system=system)

    def c3(self, fv: FittedView) -> FittedView:
        """The fitted POST view without its final assistant decision, its calls, and every later message. The
        earlier rendered history (window marker included) is unchanged; nothing backfills and no marker is added
        for the removal."""
        t = fv.terminal_msg
        if t is None:
            kept = fv.kept
            removed = 0
        else:
            kept = tuple(b for b in fv.kept if b.msg < t)
            removed = len(fv.kept) - len(kept)
        text = compose(fv.system, fv.request_text, [b.text for b in kept], fv.dropped, fv.request_cut)
        counts = self._measure([text], False)[0]
        counters = dict(fv.counters)
        terminal_kept = t is not None and any(b.kind == "decision" and b.role == "assistant" and b.msg == t
                                              for b in fv.kept)
        counters.update({
            "c3_events_removed": removed,
            "c3_no_assistant_decision": int(t is None),
            "c3_no_events_before_terminal": int(len(kept) == 0),
            "c3_no_events_before_terminal_in_record": int(t is not None and fv.n_before_terminal == 0),
            "c3_terminal_dropped_by_window": int(t is not None and not terminal_kept),
            "tool_outputs_capped": sum(1 for b in kept if b.capped),
            "tool_chars_removed": sum(b.capped for b in kept),
        })
        return FittedView(corpus=fv.corpus, k=fv.k, view="C3", text=text,
                          exec_text="".join(b.text for b in kept), messages=r3_messages(text), counts=counts,
                          counters=counters, kept=kept, dropped=fv.dropped, request_cut=fv.request_cut,
                          request_text=fv.request_text, system=fv.system, terminal_msg=fv.terminal_msg,
                          n_events=fv.n_events, n_before_terminal=fv.n_before_terminal)

    def measure_views(self, views: Sequence[FittedView], embed: bool = False) -> None:
        """Fill ``counts`` for derived views (C2, C3) in one batch, and check they fit."""
        counts = self._measure([v.text for v in views], embed)
        for v, c in zip(views, counts):
            if not self._fits(c, embed):
                raise FitError(f"{v.view} view does not fit")
            v.counts = c


def render_cut(renderer: Renderer, cut: Cut, masked: bool = False) -> FittedView:
    """Convenience: prepare and fit one cut."""
    return renderer.fit_views([prepare(cut, renderer.keep)], [masked])[0]


def leaks(text: str, tokens: Iterable[str]) -> list[str]:
    """Forbidden strings found in a rendered text (``cbi.leak.forbidden_tokens`` gives the list)."""
    return [t for t in tokens if t in text]
