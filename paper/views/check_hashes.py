"""Acceptance check: recompute ``request_sha256`` of every rendered request and compare it with the answer files.

    python -m paper.views.check_hashes paper/data/request_hashes.json.gz [--json OUT.json]
    python -m paper.views.check_hashes ANSWERS.jsonl [ANSWERS2.jsonl ...] [--json OUT.json]

``paper/data/request_hashes.json.gz`` is the shipped list of ``[corpus, view, k, run_key, request_sha256]``, one per
request the paper's judges received (12,843). An answer file is a JSONL of manifest rows (``cbi.manifest.Row``). Only the fields ``corpus``, ``view``, ``k``,
``run_key`` and ``request_sha256`` of each row are used; every other field (the model's reply included) is dropped
the moment the line is parsed and never inspected, stored or printed. ``*.sends.jsonl`` send journals are refused.

Output: match counts per (judge, corpus, view), then every mismatch class with one example key.
Classes: ``hash_differs`` (the request was rendered, its hash differs), ``not_rendered`` (the row's (corpus, view, k,
run_key) is not a request this package renders), ``no_hash`` (the row stores no request_sha256).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("corpus", "view", "k", "run_key", "request_sha256")


def read_answer_hashes(path: Path | str) -> list[tuple]:
    """(corpus, view, k, run_key, request_sha256) per row of an answer file; nothing else is kept."""
    path = Path(path)
    if path.name.endswith(".sends.jsonl"):
        raise ValueError(f"{path.name} is a send journal; it is never read")
    if path.name.endswith(".json.gz"):
        return [tuple(r) for r in json.loads(gzip.open(path).read())]
    out = []
    with open(path, "rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(tuple(d.get(f) for f in FIELDS))
            del d
    return out


def judge_name(path: Path | str) -> str:
    stem = Path(path).name.split(".")[0]
    return stem.removeprefix("frontier_")


def compare(rendered: dict, rows: list[tuple]) -> tuple[Counter, Counter, dict]:
    """rendered: {(corpus, view, k, run_key): sha}. Returns (matches, totals) by (corpus, view) and examples by class."""
    match, total, examples = Counter(), Counter(), {}
    classes = Counter()
    for corpus, view, k, run_key, sha in rows:
        total[(corpus, view)] += 1
        ident = (corpus, view, k, run_key)
        mine = rendered.get(ident)
        if sha is None:
            cls = "no_hash"
        elif mine is None:
            cls = "not_rendered"
        elif mine != sha:
            cls = "hash_differs"
        else:
            match[(corpus, view)] += 1
            continue
        classes[(cls, corpus, view)] += 1
        examples.setdefault((cls, corpus, view), {"corpus": corpus, "view": view, "k": k, "run_key": run_key,
                                                  "stored": sha, "rendered": mine})
    return match, total, {"classes": classes, "examples": examples}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("answers", nargs="+")
    ap.add_argument("--json", help="write the full report here")
    args = ap.parse_args(argv)

    from .boards import load_boards
    from .build import iter_requests

    t0 = time.time()
    boards = load_boards()
    print(f"boards loaded: { {c: len(b) for c, b in boards.items()} } in {time.time() - t0:.0f}s", flush=True)
    rendered, conflicts = {}, 0
    n = 0
    for req in iter_requests(boards):
        ident = req.ident
        if ident in rendered:
            conflicts += 1
        rendered[ident] = req.sha256
        n += 1
        if n % 2000 == 0:
            print(f"  rendered {n} requests, {time.time() - t0:.0f}s", flush=True)
    print(f"rendered {n} requests ({conflicts} duplicate identities) in {time.time() - t0:.0f}s", flush=True)

    report = {"rendered": n, "judges": {}}
    ok = True
    for path in args.answers:
        j = judge_name(path)
        rows = read_answer_hashes(path)
        match, total, info = compare(rendered, rows)
        # an identity may be stored more than once (resends); count distinct identities too
        distinct = len({(r[0], r[1], r[2], r[3]) for r in rows})
        print(f"\n== {j}: {len(rows)} rows, {distinct} distinct (corpus, view, k, run_key) ==")
        per = {}
        for (corpus, view) in sorted(total):
            m, t = match[(corpus, view)], total[(corpus, view)]
            print(f"  {corpus:9s} {view:5s} {m:5d} / {t:5d} match")
            per[f"{corpus}|{view}"] = [m, t]
            ok &= (m == t)
        for (cls, corpus, view), cnt in sorted(info["classes"].items()):
            print(f"  MISMATCH {cls} {corpus} {view}: {cnt}; example {info['examples'][(cls, corpus, view)]}")
        report["judges"][j] = {"rows": len(rows), "distinct": distinct, "per_corpus_view": per,
                               "matched": sum(match.values()), "mismatch_classes": [
            {"class": c, "corpus": co, "view": v, "count": cnt, "example": info["examples"][(c, co, v)]}
            for (c, co, v), cnt in sorted(info["classes"].items())]}
        print(f"  total {sum(match.values())} / {len(rows)}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"\nall rows match: {ok}; {time.time() - t0:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
