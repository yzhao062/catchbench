#!/usr/bin/env python
"""Score a new auditor on exactly the views the paper's LLM judges read, without the GRADE repository.

    python paper/score_auditor.py paper/examples/length_auditor.py --out length_auditor.json.gz

``AUDITOR`` is a Python file (or an importable module name) that defines ``score(messages) -> float``. ``messages`` is the
OpenAI-format chat request one judge received: ``[{"role": "system", ...}, {"role": "user", ...}]``, the same list the
judges' ``request_sha256`` is computed on. A higher score means "more likely to fail".

The script loads the SWE-Gym and tau-bench board runs of ``data/firstk/folds.json`` from the pinned upstream revisions
(``paper/views/boards.py``), renders every request (view ``full`` at k in 4, 6, 8, 12, 16, 24, 32 where ``n_steps > k`` and at
``post``; controls ``C1`` at k in 4, 12, 24, ``post``; ``C2`` with k = null; ``C3`` at ``post``), calls ``score`` once per
request, and writes the rows

    [corpus, view, k, run_key, parsed, parse_status]

as a gzip JSON list in the format of ``paper/data/judges/*.json.gz`` (compact separators, rows sorted by
(corpus, view, str(k), run_key)). ``parsed`` is the returned score; ``parse_status`` is ``ok`` for a finite number and
``invalid_score`` (with ``parsed`` null) when ``score`` returns something else or raises. The paper's judge files carry the
statuses ``ok``, ``retry_ok`` and ``invalid_50`` of a model reply.
"""
from __future__ import annotations

import argparse
import gzip
import importlib
import importlib.util
import io
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_auditor(spec: str):
    """The ``score`` function of a Python file path or of an importable module name."""
    path = Path(spec)
    if spec.endswith(".py") or path.exists():
        if not path.exists():
            raise FileNotFoundError(spec)
        mod_spec = importlib.util.spec_from_file_location(path.stem, path.resolve())
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[path.stem] = module
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(spec)
    fn = getattr(module, "score", None)
    if not callable(fn):
        raise AttributeError(f"{spec} defines no callable score(messages) -> float")
    return fn


def _sort_key(row: list) -> tuple:
    return (row[0], row[1], str(row[2]), row[3])


def score_rows(fn, requests) -> tuple[list, dict]:
    """Rows [corpus, view, k, run_key, parsed, parse_status] for every request, and status counts."""
    rows, status = [], {}
    for req in requests:
        try:
            value = fn(req.messages)
            value = float(value)
            ok = math.isfinite(value)
        except Exception:
            ok, value = False, None
        parsed, st = (value, "ok") if ok else (None, "invalid_score")
        status[st] = status.get(st, 0) + 1
        rows.append([req.corpus, req.view, req.k, req.run_key, parsed, st])
    rows.sort(key=_sort_key)
    return rows, status


def write_rows(path: Path, rows: list) -> None:
    """A gzip JSON list in the byte layout of paper/data/judges/*.json.gz (compact JSON, no mtime, name in the header)."""
    payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    name = Path(path).name.removesuffix(".gz")
    buf = io.BytesIO()
    with gzip.GzipFile(filename=name, mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        gz.write(payload)
    Path(path).write_bytes(buf.getvalue())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("auditor", help="Python file or module name defining score(messages) -> float")
    ap.add_argument("--out", help="output .json.gz (default: <auditor name>.json.gz in the current directory)")
    ap.add_argument("--corpus", choices=("swegym", "taubench"), action="append",
                    help="restrict to a corpus (repeatable; default both)")
    ap.add_argument("--runs", type=int, default=0, help="only the first N runs per corpus (a quick try)")
    args = ap.parse_args(argv)

    from paper.views.boards import load_boards
    from paper.views.build import iter_requests

    t0 = time.time()
    fn = load_auditor(args.auditor)
    boards = load_boards(corpora=tuple(args.corpus or ("swegym", "taubench")))
    if args.runs:
        for b in boards.values():
            b.runs = b.runs[:args.runs]
    t_load = time.time() - t0
    rows, status = score_rows(fn, iter_requests(boards))
    out = Path(args.out) if args.out else Path.cwd() / (Path(args.auditor).stem + ".json.gz")
    write_rows(out, rows)
    t_all = time.time() - t0
    print(json.dumps({"out": str(out), "rows": len(rows), "status": status,
                      "seconds_load_boards": round(t_load, 1), "seconds_total": round(t_all, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
