"""Run every reader fit in dependency order, then ``paper.fit.check``.

    python -m paper.fit.run --out DIR [--embed-manifest M --embed-out V]

Stages (each a ``python -m`` call, so each sets its own thread counts before numpy loads): ``structural``,
``pools``, ``texts``, ``r2``, ``r2_c2``, and ``r5`` when the embedding manifest and vectors are given
(``paper.fit.embed_manifest`` writes the manifest). Each stage writes under ``DIR/<stage>``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--embed-manifest", type=Path)
    ap.add_argument("--embed-out", type=Path)
    args = ap.parse_args()
    if (args.embed_manifest is None) != (args.embed_out is None):
        ap.error("--embed-manifest and --embed-out go together")
    o = args.out.resolve()
    stages = [
        ("structural", ["--out-dir", o / "structural"]),
        ("pools", ["--out-dir", o / "pools"]),
        ("texts", ["--r5-dir", o / "pools", "--out", o / "texts"]),
        ("r2", ["--r5-dir", o / "pools", "--r5-texts-dir", o / "texts", "--strict-json",
                o / "structural" / "strict_structural.json", "--out-dir", o / "r2"]),
        ("r2_c2", ["--r5-dir", o / "pools", "--r5-texts-dir", o / "texts", "--r2-dir", o / "r2",
                   "--out-dir", o / "r2_c2"]),
    ]
    if args.embed_manifest:
        stages.append(("r5", ["--embed-manifest", args.embed_manifest, "--embed-out", args.embed_out,
                              "--r5-dir", o / "pools", "--r5-texts-dir", o / "texts", "--out-dir", o / "r5"]))
    for name, extra in stages:
        print(f"== paper.fit.{name}", flush=True)
        subprocess.run([sys.executable, "-m", f"paper.fit.{name}", *map(str, extra)], check=True)
    no_r5 = [] if args.embed_manifest else ["--no-r5"]
    return subprocess.run([sys.executable, "-m", "paper.fit.check", str(o), *no_r5]).returncode


if __name__ == "__main__":
    sys.exit(main())
