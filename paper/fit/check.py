"""Compare a fit run's outputs with the files the paper used.

    python -m paper.fit.check DIR [--no-r5]      # DIR as written by python -m paper.fit.run --out DIR

Every file is required, the R5 scores included; ``--no-r5`` checks a run made without embeddings.

The score and result files are compared byte for byte with ``paper/data``. The pool and text-index files record the
Python and numpy versions and the local Hugging Face snapshot path that wrote them, so they are compared through the
SHA-256 of their canonical JSON with every ``python``, ``numpy``, and ``snapshot_dir`` field removed
(``golden.json``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
FINAL = {
    "structural/strict_structural.json": "strict_structural.json",
    "r2/r2_scores.jsonl": "r2_scores.jsonl",
    "r2/r2_results.json": "r2_results.json",
    "r2_c2/r2_c2_scores.jsonl": "r2_c2_scores.jsonl",
    "r2_c2/r2_c2_results.json": "r2_c2_results.json",
    "r5/r5_scores.jsonl": "r5_scores.jsonl",
}


def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in ("python", "numpy", "snapshot_dir")}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def stripped_sha256(path: Path) -> str:
    if path.suffix == ".jsonl":
        rows = [_strip(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]
    else:
        rows = _strip(json.loads(path.read_text(encoding="utf-8")))
    text = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check(out: Path, r5: bool = True) -> int:
    bad = 0
    golden = json.loads((HERE / "golden.json").read_text(encoding="utf-8"))["stripped_sha256"]
    for rel, want in golden.items():
        got = out / rel
        status = "MISSING" if not got.is_file() else ("OK" if stripped_sha256(got) == want else "DIFFERS")
        bad += status != "OK"
        print(f"{status:8s} {rel}")
    for rel, name in FINAL.items():
        if rel.startswith("r5/") and not r5:
            continue
        got = out / rel
        if not got.is_file():
            status = "MISSING"
        else:
            status = "OK" if got.read_bytes() == (DATA / name).read_bytes() else "DIFFERS"
        bad += status in ("MISSING", "DIFFERS")
        print(f"{status:8s} {rel}  (paper/data/{name})")
    skipped = not r5
    done = "all compared fit outputs identical (r5 not run)" if skipped else "all fit outputs identical"
    print(done if not bad else f"{bad} file(s) missing or different")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-r5", action="store_true", help="leave out the R5 scores (a run without embeddings)")
    a = ap.parse_args()
    sys.exit(check(a.out, r5=not a.no_r5))
