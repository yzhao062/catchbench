"""r5: Qwen3-Embedding-4B features + the shared L2 logistic-regression procedure (cbi_fit.py).

R5 differs from R2b only in the feature map: the partitions come from paper.fit.r2.build_partitions (the same
training rows, sources, inner folds, and disjointness checks), and each row's item is an index into the
frozen embedding matrix (cbi_fit.ArrayFeatures), so nothing is fitted on held-out text.

Inputs: the manifest that paper.fit.embed_manifest writes and one vector per manifest row (7,255 board views and
30,591 outside-pool texts; see README). Output: r5_scores.jsonl (one
held-out score per board run and point), which python -m paper.replay reads, and r5_fit_log.json.

Usage (EMBED_MANIFEST, EMBED_OUT: the embedding manifest and the vectors, see README; POOLS, TEXTS as for paper.fit.r2):
    python -m paper.fit.r5 --embed-manifest EMBED_MANIFEST --embed-out EMBED_OUT --r5-dir POOLS --r5-texts-dir TEXTS --out-dir D
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np  # noqa: E402

POST = "post"


def _k(v):
    return v if v == POST else int(v)


def load_embeddings(embed_manifest: Path, embed_out: Path):
    """Matrix of embeddings and {(corpus, k, run_key, pool): row index}; every manifest row must be present."""
    want = {}
    for line in open(embed_manifest, "rb"):
        r = json.loads(line)
        want[r["key"]] = (r["corpus"], _k(r["k"]), r["run_key"], (r.get("extra") or {}).get("pool", "board"))
    index, vecs = {}, []
    for line in open(embed_out, "rb"):
        r = json.loads(line)
        slot = want.get(r["key"])
        if slot is None:
            raise ValueError(f"embedding row {r['key'][:12]} is not in the manifest")
        if slot in index:
            raise ValueError(f"duplicate embedding for {slot}")
        v = np.asarray(r["extra"]["embedding"], dtype=np.float32)
        index[slot] = len(vecs)
        vecs.append(v)
    missing = len(want) - len(index)
    if missing:
        raise SystemExit(f"{missing} of {len(want)} embeddings missing; wait for the run to finish")
    M = np.vstack(vecs)
    dims = {v.shape[0] for v in vecs}
    assert len(dims) == 1, dims
    norms = np.linalg.norm(M, axis=1)
    return M, index, {"n_rows": int(M.shape[0]), "dim": int(M.shape[1]),
                      "norm_min": float(norms.min()), "norm_max": float(norms.max()),
                      "n_board": sum(1 for s in index if s[3] == "board"),
                      "n_outside": sum(1 for s in index if s[3] == "outside")}


def main():
    from paper.fit import r2 as run_r2
    from paper.fit.boards import SWEGYM_BALANCED, SWEGYM_SHARD_ORDER, load_boards, swegym_version
    from paper.fit.cbi_fit import ArrayFeatures, fit_partitions, C_GRID
    from paper.fit.folds import load_folds

    ap = argparse.ArgumentParser()
    ap.add_argument("--board-version", default=None, choices=(SWEGYM_BALANCED,))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--embed-manifest", type=Path, required=True)
    ap.add_argument("--embed-out", type=Path, required=True)
    ap.add_argument("--r5-dir", type=Path, required=True)
    ap.add_argument("--r5-texts-dir", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    version = swegym_version(args.board_version)
    out_dir, r5_dir, r5_texts_dir = args.out_dir, args.r5_dir, args.r5_texts_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    M, index, emb_stats = load_embeddings(embed_manifest=args.embed_manifest, embed_out=args.embed_out)
    print(f"embeddings {emb_stats} in {time.time() - t0:.0f}s", flush=True)
    boards = load_boards(swegym_version=version)
    folds = load_folds(swegym_version=version)

    views = {}
    for (corpus, k, run_key, pool), i in index.items():
        if pool == "board":
            views.setdefault(corpus, {}).setdefault(k, {})[run_key] = i
    outside = []
    for line in open(r5_texts_dir / "r5_texts_index.jsonl", encoding="utf-8"):
        r = json.loads(line)
        r["text"] = index[(r["corpus"], _k(r["k"]), r["run_key"], "outside")]
        outside.append(r)

    parts, checks = run_r2.build_partitions(boards, folds, views, outside, r5_dir=r5_dir)
    score_keys = [p.meta.pop("_score_keys") for p in parts]
    t0 = time.time()
    scores, log, _ = fit_partitions(parts, functools.partial(ArrayFeatures, M), grid=C_GRID, n_jobs=args.n_jobs)
    print(f"fit {len(parts)} partitions in {time.time() - t0:.0f}s", flush=True)

    rows = []
    for pi, p in enumerate(parts):
        board = boards[p.corpus]
        fold = folds.outer_ids(board)
        for k in run_r2.POINTS:
            assert len(scores[pi][k]) == len(score_keys[pi][k])
            for key, s in zip(score_keys[pi][k], scores[pi][k]):
                i = board.index_of(key)
                rows.append({"corpus": p.corpus, "run_key": key, "k": k, "fold": int(fold[i]),
                             "label": int(board.runs[i].label), "r5": float(s)})
    rows.sort(key=lambda r: (r["corpus"], str(r["k"]), r["run_key"]))
    out = out_dir / "r5_scores.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (out_dir / "r5_fit_log.json").write_text(json.dumps({
        "procedure": "cbi_fit.fit_partitions", "feature_map": "ArrayFeatures(Qwen3-Embedding-4B, last-token pooling, "
        "L2-normalized, from the --embed-out vectors)", "embeddings": emb_stats,
        "C_grid": [float(c) for c in C_GRID], "partition_leakage": checks, "scores_sha256": digest,
        "n_scores": len(rows), "fits": log}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(rows)} rows, sha256 {digest[:12]})", flush=True)


if __name__ == "__main__":
    main()
