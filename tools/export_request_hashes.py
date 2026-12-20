"""Export the SHA-256 of every request the paper's judges were sent, without the requests.

The answer files and request manifests carry one ``request_sha256`` per (corpus, view, k, run key). This script
keeps only those five fields and writes ``paper/data/request_hashes.json.gz``: the tau-bench rows as shipped, and
the SWE-Gym rows from the six judges' request manifests on the repository-balanced board, checking that every
judge was sent the same request for the same identity (``tools/export_paper_balanced.request_hash_rows``, which
``tools/export_paper_balanced.py`` also runs). ``paper/views`` renders the requests from the pinned upstream
traces, and ``tests/test_paper_views.py`` checks the rendered hashes against this file, so anyone can confirm that
a new auditor reads exactly what the judges read.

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
sys.path.insert(0, str(ROOT / "tools"))

from export_paper_balanced import DATA, request_hash_rows  # noqa: E402

OUT = DATA / "request_hashes.json.gz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", required=True, type=Path)
    args = ap.parse_args()
    rows = request_hash_rows(args.experiments.resolve())
    payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    with gzip.GzipFile(OUT, "wb", mtime=0) as fh:
        fh.write(payload)
    print(f"{len(rows)} request identities -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
