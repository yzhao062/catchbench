"""Every request the paper's LLM judges received, rendered from the board runs, and ``request_sha256``.

Ported from ``catchbench-impact/scripts/build_manifest.py`` (``build_corpus``) and ``cbi/manifest.py`` (the hash). The
loop is the manifest build's own: per run, view ``full`` at each k in ``KS`` with ``n_steps > k`` and at ``post``;
``C1`` (every lexical field of the retained events masked) at k in (4, 12, 24) and ``post``; ``C2`` (system prompt and
first request only, ``k = None``); ``C3`` (the ``post`` view without its final assistant decision, ``k = "post"``).
All views of a run are fitted to the same windows the experiments used: the largest window of the most recent events
whose chat request fits Qwen3.5-27B, gpt-oss-120b and Mistral-Small-3.2 at 32,768 tokens less each output allowance,
and whose text fits Qwen3-Embedding-4B (``render.default_context``).

``request_sha256(messages)`` is SHA-256 of the canonical JSON of the chat messages (sorted keys, separators
``(",", ":")``, non-ASCII kept), as ``cbi.manifest.request_sha256`` computes it and as every runner re-checks it before
sending a request (``runners/cbi_runner/common.py``).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable, Iterator

from . import KS, POST
from .cut import cut_run
from .render import Renderer, default_context, prepare

CONTROL_KS = (4, 12, 24)                  # C1 at these and at POST
VIEWS = ("full", "C1", "C2", "C3")


def canonical_json(obj) -> str:
    """Deterministic JSON: sorted keys, fixed separators, non-ASCII kept (``cbi.manifest.canonical_json``)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_sha256(request) -> str:
    """SHA-256 of the rendered request: a string as is, anything else as canonical JSON (``cbi.manifest``)."""
    if isinstance(request, bytes):
        return hashlib.sha256(request).hexdigest()
    return sha256_text(request if isinstance(request, str) else canonical_json(request))


@dataclass(frozen=True)
class Request:
    corpus: str            # swegym | taubench
    view: str              # full | C1 | C2 | C3
    k: int | str | None    # an int of KS, "post", or None (C2)
    run_key: str           # "run_id|instance_id" or "agent_file|domain|task_id"
    messages: list         # the OpenAI-format chat request the judges received
    text: str              # the fitted text inside the user message
    counters: dict         # request cuts, window cuts, tool-output caps

    @property
    def sha256(self) -> str:
        return request_sha256(self.messages)

    @property
    def ident(self) -> tuple:
        return (self.corpus, self.view, self.k, self.run_key)


def make_renderer(margin: int = 0) -> Renderer:
    """The production renderer: three open-judge tokenizers + the embedder bound the window (no margin)."""
    return Renderer(default_context(margin=margin))


def iter_requests(boards: dict, renderer: Renderer | None = None, chunk: int = 32,
                  run_keys: Iterable[str] | None = None) -> Iterator[Request]:
    """Yield every request of every board run, corpus by corpus and run by run (``chunk`` runs per tokenizer batch).

    ``run_keys`` restricts the runs (a set of ``Run.key_str``); the views of a kept run do not depend on the others.
    """
    R = renderer or make_renderer()
    keep = None if run_keys is None else set(run_keys)
    for corpus, board in boards.items():
        runs = [r for r in board.runs if keep is None or r.key_str in keep]
        for c0 in range(0, len(runs), chunk):
            part = runs[c0:c0 + chunk]
            preps, masks, meta, post_prep = [], [], [], {}
            for r in part:
                for k in list(KS) + [POST]:
                    if k != POST and not r.n_steps > k:
                        continue
                    prep = prepare(cut_run(r, k), R.keep)
                    preps.append(prep)
                    masks.append(k == POST or k in CONTROL_KS)
                    meta.append((r, k))
                    if k == POST:
                        post_prep[r.key_str] = prep
            fvs = R.fit_views(preps, masks)
            c1s = [(r, k, R.c1(fv)) for (r, k), fv in zip(meta, fvs) if fv.masked_text is not None]
            c2s = [(r, R.c2(post_prep[r.key_str].system, post_prep[r.key_str].request)) for r in part]
            post_fv = {r.key_str: fv for (r, k), fv in zip(meta, fvs) if k == POST}
            c3s = [(r, R.c3(post_fv[r.key_str])) for r in part]
            R.measure_views([v for _, v in c2s])
            R.measure_views([v for _, v in c3s])

            items = [(r, k, "full", fv) for (r, k), fv in zip(meta, fvs)]
            items += [(r, k, "C1", v) for r, k, v in c1s]
            items += [(r, None, "C2", v) for r, v in c2s]
            items += [(r, POST, "C3", v) for r, v in c3s]
            for r, k, view, v in items:
                yield Request(corpus, view, k, r.key_str, v.messages, v.text, dict(v.counters))
