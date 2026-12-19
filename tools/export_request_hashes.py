"""Export the SHA-256 of every request the paper's judges were sent, without the requests.

The frontier answer files and the open judges' final request manifest carry one ``request_sha256`` per
(corpus, view, k, run key). This script keeps only those five fields, checks that every judge was sent the
same request for the same identity, and writes ``paper/data/request_hashes.json.gz``. ``paper/views`` renders
the requests from the pinned upstream traces, and ``tests/test_paper_views.py`` checks the rendered hashes
against this file, so anyone can confirm that a new auditor reads exactly what the judges read.

    python tools/export_request_hashes.py --experiments /path/to/experiments/catchbench-impact
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper.views.check_hashes import read_answer_hashes  # noqa: E402

SOURCES = ("results/r3/frontier_gpt62sol.jsonl", "results/r3/frontier_claudeopus55.jsonl",
           "results/r3/frontier_gemini4neon.jsonl", "results/r3/manifest_final_open.jsonl")
OUT = ROOT / "paper" / "data" / "request_hashes.json.gz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", required=True, type=Path)
    args = ap.parse_args()
    seen: dict[tuple, str] = {}
    for rel in SOURCES:
        for corpus, view, k, run_key, sha in read_answer_hashes(args.experiments / rel):
            ident = (corpus, view, k, run_key)
            if seen.setdefault(ident, sha) != sha:
                raise SystemExit(f"two different requests for {ident}")
    rows = sorted(([*ident, sha] for ident, sha in seen.items()), key=lambda r: (r[0], r[1], str(r[2]), r[3]))
    payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    with gzip.GzipFile(OUT, "wb", mtime=0) as fh:
        fh.write(payload)
    print(f"{len(rows)} request identities -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
