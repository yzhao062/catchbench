"""Render the R5 outside-pool training texts for Qwen3-Embedding-4B (no embeddings, no model calls).

Loads the 294-run SWE-Gym R5 draw and the 4,196 tau-bench outside runs via r5_pools,
applies the board's exact chronological visibility cut (paper.views.cut.cut_run), fits each
embedding text using the board's exact renderer (paper.views) constrained ONLY
to Qwen3-Embedding-4B (32,768 tokens including the appended end-of-text token, no output
allowance), verifies counts against r5_fit_counts.json and leak/traceability checks via
paper.fit.leak, and stores texts by SHA-256 under OUT/r5_texts/<hh>/<sha>.json plus
OUT/r5_texts_index.jsonl and OUT/r5_texts_summary.json.

    python -m paper.fit.texts --r5-dir POOLS --out DIR     # POOLS: the output of paper.fit.pools
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from paper.fit import KS, POST, SEED  # noqa: E402
from paper.fit._grade import grade  # noqa: E402
from paper.fit.boards import (  # noqa: E402
    Board,
    Run,
    SWEGYM,
    SWEGYM_BALANCED,
    SWEGYM_SHARD_ORDER,
    TAUBENCH,
    load_boards,
    swegym_version,
)
from paper.fit.leak import check_traceability, forbidden_tokens, natural_hits  # noqa: E402
from paper.fit.manifest import canonical_json, sha256_text  # noqa: E402
from paper.fit.pools import (  # noqa: E402
    EXPECTED_SWEGYM_POOL_COUNTS,
    SWEGYM_DRAW_CAP,
    _resolve_tau_task_id,
    _tau_snapshot_dir,
    draw_swegym_r5,
    load_swegym_outside_pool,
    load_taubench_outside_pool,
)
from paper.views.cut import cut_run  # noqa: E402
from paper.views.models import EMBED_MAX_LEN, EMBED_MODEL_ID, EMBED_REVISION  # noqa: E402
from paper.views.render import FitContext, Renderer, Tk, leaks, prepare  # noqa: E402
from paper.views.toks import get_tok, tokenizer_provenance  # noqa: E402

EMBED_KEY = "qwen3_embedding_4b"


class TextStore:
    """Store each rendered embedding text once by SHA-256 under r5_texts/<hh>/<sha>.json."""

    def __init__(self, root: Path):
        self.root = root / "r5_texts"
        self.written = 0
        self.reused = 0
        self.bytes_written = 0
        self.shas: set[str] = set()

    def put(self, sha: str, text: str) -> str:
        rel = f"r5_texts/{sha[:2]}/{sha}.json"
        path = self.root / sha[:2] / f"{sha}.json"
        self.shas.add(sha)
        if path.exists():
            self.reused += 1
            return rel
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
        path.write_bytes(payload)
        self.written += 1
        self.bytes_written += len(payload)
        return rel


def load_swegym_drawn_runs(
    board_sw: Board,
    draw_path: Path,
    expected_drawn: int | None = None,
) -> list[tuple[Run, dict]]:
    """Load the SWE-Gym R5 drawn runs with their raw messages as Run objects."""
    sw_outside, _ = load_swegym_outside_pool(board_sw)
    sw_drawn, sw_draw_spec = draw_swegym_r5(sw_outside, seed=SEED, cap=SWEGYM_DRAW_CAP)

    ref_draw = json.loads(draw_path.read_text(encoding="utf-8"))
    if [r["run_key"] for r in sw_drawn] != ref_draw["keys"]:
        raise AssertionError(f"SWE-Gym R5 draw keys differ from {draw_path}")
    want_n = expected_drawn if expected_drawn is not None else len(ref_draw["keys"])
    if len(sw_drawn) != want_n:
        raise AssertionError(f"Expected {want_n} SWE-Gym drawn runs, got {len(sw_drawn)}")

    by_shard: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in sw_drawn:
        by_shard[r["shard"]][r["row_idx"]] = r

    g = grade()
    sw = g.swegym
    loaded_by_key: dict[str, tuple[Run, dict]] = {}

    for shard, targets in sorted(by_shard.items()):
        path = hf_hub_download(sw.REPO, shard, repo_type="dataset", revision=g.revisions["SWE-Gym"])
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        tcol = sw._traj_col(names)
        cols = [c for c in (tcol, "resolved", "run_id", "instance_id") if c in names]
        row_idx = 0
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            d = batch.to_pydict()
            n_rows = len(d[tcol])
            for i in range(n_rows):
                if row_idx in targets:
                    meta = targets[row_idx]
                    traj = d[tcol][i]
                    if isinstance(traj, str):
                        traj = json.loads(traj)
                    rid = str(d["run_id"][i])
                    iid = str(d["instance_id"][i])
                    resolved = int(d["resolved"][i]) if "resolved" in d else 0
                    label = 1 - resolved
                    steps = sw.to_steps(traj)
                    if rid != meta["run_id"] or iid != meta["instance_id"]:
                        raise AssertionError(f"Row mismatch at {shard}:{row_idx}")
                    if label != meta["label"] or len(steps) != meta["n_steps"]:
                        raise AssertionError(f"Label/steps mismatch for {meta['run_key']}")
                    run = Run(
                        corpus=SWEGYM,
                        key=(rid, iid, f"{meta['shard_idx']}:{meta['row_idx']}"),
                        label=label,
                        n_steps=len(steps),
                        messages=traj,
                    )
                    if run.key_str != meta["run_key"]:
                        raise AssertionError(f"Run key mismatch: {run.key_str} != {meta['run_key']}")
                    loaded_by_key[meta["run_key"]] = (
                        run,
                        {
                            "source": rid,
                            "task_group": iid,
                        },
                    )
                row_idx += 1

    if len(loaded_by_key) != len(sw_drawn):
        raise AssertionError(f"Loaded {len(loaded_by_key)} SWE-Gym runs, expected {len(sw_drawn)}")
    return [loaded_by_key[r["run_key"]] for r in sw_drawn]


def load_taubench_outside_runs(board_tau: Board) -> list[tuple[Run, dict]]:
    """Load the 4,196 tau-bench outside runs (26 agent-model files) with raw messages as Run objects."""
    tau_meta, _ = load_taubench_outside_pool(board_tau)
    if len(tau_meta) != 4196:
        raise AssertionError(f"Expected 4,196 tau-bench outside runs, got {len(tau_meta)}")
    meta_by_key = {r["run_key"]: r for r in tau_meta}
    if len(meta_by_key) != len(tau_meta):
        raise AssertionError("Duplicate run_key in tau-bench outside pool")

    g = grade()
    tau = g.tau
    snap = _tau_snapshot_dir(g)
    board_models = {r.agent_model for r in board_tau.runs}
    outside_files = [p for p in sorted(snap.glob("*.jsonl")) if p.stem not in board_models]
    if len(outside_files) != 26:
        raise AssertionError(f"Expected 26 outside tau-bench files, got {len(outside_files)}")

    loaded_by_key: dict[str, tuple[Run, dict]] = {}
    for p in outside_files:
        stem = p.stem
        for rec in tau.load_runs([str(p)]):
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                continue
            er = rec.get("eval_result") or {}
            if "db_match" not in er:
                continue
            steps = tau.to_steps(msgs, rec.get("model_path", "model"))
            if len(steps) < 2:
                continue
            domain = str(rec.get("task_name"))
            task_id, _ = _resolve_tau_task_id(rec, domain)
            rk = f"{stem}|{domain}|{task_id}"
            meta = meta_by_key.get(rk)
            if meta is None:
                raise AssertionError(f"Unexpected tau-bench run_key {rk}")
            label = 0 if bool(er["db_match"]) else 1
            if label != meta["label"] or len(steps) != meta["n_steps"]:
                raise AssertionError(f"Label/steps mismatch for {rk}")
            run = Run(
                corpus=TAUBENCH,
                key=(stem, domain, task_id),
                label=label,
                n_steps=len(steps),
                messages=msgs,
                agent_model=stem,
                domain=domain,
                task_id=task_id,
            )
            if run.key_str != rk or run.group_str != meta["group_str"]:
                raise AssertionError(f"Key/group mismatch for {rk}")
            loaded_by_key[rk] = (
                run,
                {
                    "source": stem,
                    "task_group": run.group_str,
                },
            )

    if len(loaded_by_key) != len(tau_meta):
        raise AssertionError(f"Loaded {len(loaded_by_key)} tau-bench runs, expected {len(tau_meta)}")
    return [loaded_by_key[r["run_key"]] for r in tau_meta]


def compute_leak_filter(runs: list[Run]) -> tuple[list[str], dict[str, int]]:
    """Compute forbidden tokens for an outside corpus, separating any naturally occurring raw-message tokens."""
    outside_board = Board(runs[0].corpus, runs)
    all_forb = forbidden_tokens(outside_board)
    nat = {k: v for k, v in natural_hits(outside_board, all_forb).items() if v > 0}
    # In SWE-Gym, 'task_name' occurs naturally in hydra repo source code; all other outcome/agent tokens must have 0 hits.
    unexpected_nat = {k: v for k, v in nat.items() if not (outside_board.corpus == SWEGYM and k == "task_name")}
    if unexpected_nat:
        raise AssertionError(f"Unexpected natural hits in {outside_board.corpus} raw messages: {unexpected_nat}")
    strict_forb = [t for t in all_forb if t not in nat]
    return strict_forb, nat


def process_corpus(
    corpus: str,
    run_items: list[tuple[Run, dict]],
    renderer: Renderer,
    store: TextStore,
    chunk: int,
    log,
) -> tuple[list[dict], dict]:
    runs = [r for r, _ in run_items]
    strict_forb, nat_hits = compute_leak_filter(runs)

    index_rows: list[dict] = []
    leak_hits: list[tuple] = []
    trace_problems: list[tuple] = []
    callid_hits = 0
    toolu_hits = 0
    t0 = time.time()

    for c0 in range(0, len(run_items), chunk):
        batch = run_items[c0 : c0 + chunk]
        preps = []
        meta = []
        cids_by_key: dict[str, set[str]] = {}
        for run, info in batch:
            post_cut = cut_run(run, POST)
            cids_by_key[run.key_str] = {e.call_id for e in post_cut.events if e.call_id}
            for k in list(KS) + [POST]:
                if k != POST and not run.n_steps > k:
                    continue
                cut = post_cut if k == POST else cut_run(run, k)
                probs = check_traceability(cut, run.messages)
                if probs:
                    trace_problems.append((run.key_str, k, probs[:3]))
                preps.append(prepare(cut, renderer.keep))
                meta.append((run, info, k))

        fvs = renderer.fit_views(preps, masked=None, view="full")
        for (run, info, k), fv in zip(meta, fvs):
            hits = leaks(fv.text, strict_forb)
            if hits:
                leak_hits.append((run.key_str, k, hits))
            for cid in cids_by_key[run.key_str]:
                if cid in fv.text:
                    callid_hits += 1
            if "toolu_" in fv.text:
                toolu_hits += 1

            n_tok = int(fv.counts[EMBED_KEY])
            if n_tok > EMBED_MAX_LEN:
                raise AssertionError(f"Text exceeds {EMBED_MAX_LEN} tokens: {run.key_str} k={k} ({n_tok})")

            sha = sha256_text(fv.text)
            store.put(sha, fv.text)
            index_rows.append(
                {
                    "corpus": corpus,
                    "source": info["source"],
                    "run_key": run.key_str,
                    "k": k,
                    "label": run.label,
                    "task_group": info["task_group"],
                    "sha256": sha,
                    "embedding_tokens": n_tok,
                    "cut_counters": dict(fv.counters),
                }
            )
        done = min(c0 + chunk, len(run_items))
        log(f"  {corpus}: {done}/{len(run_items)} runs, {len(index_rows)} texts, {time.time() - t0:.1f}s")

    if trace_problems:
        raise AssertionError(f"{corpus}: traceability failed on {len(trace_problems)} cuts, first: {trace_problems[0]}")
    if leak_hits:
        raise AssertionError(f"{corpus}: leak check failed on {len(leak_hits)} views, first: {leak_hits[0]}")
    if callid_hits:
        raise AssertionError(f"{corpus}: {callid_hits} call_id strings leaked into text")
    if toolu_hits:
        raise AssertionError(f"{corpus}: {toolu_hits} 'toolu_' occurrences in rendered text")

    diag = {
        "natural_hits_in_raw_messages": nat_hits,
        "strict_forbidden_token_count": len(strict_forb),
        "leak_hits": 0,
        "traceability_problems": 0,
        "call_id_text_hits": 0,
        "toolu_hits": 0,
    }
    return index_rows, diag


def summarize_and_verify(
    all_rows: list[dict],
    store: TextStore,
    diag_by_corpus: dict[str, dict],
    out_dir: Path,
    elapsed_s: float,
    fit_counts_path: Path,
    swegym_runs: int | None = None,
    board_version: str = SWEGYM_SHARD_ORDER,
) -> dict:
    ref_counts = json.loads(fit_counts_path.read_text(encoding="utf-8"))["embedding_text_counts"]

    # 1. Check counts against r5_fit_counts.json
    per_corpus_k: dict[str, Counter] = defaultdict(Counter)
    for row in all_rows:
        per_corpus_k[row["corpus"]][str(row["k"])] += 1

    for corpus in (SWEGYM, TAUBENCH):
        want_total = ref_counts[corpus]["outside_total"]
        got_total = sum(per_corpus_k[corpus].values())
        if got_total != want_total:
            raise AssertionError(f"{corpus} outside count {got_total} != {want_total}")
        for k_str, k_info in ref_counts[corpus]["per_k"].items():
            if per_corpus_k[corpus][k_str] != k_info["outside"]:
                raise AssertionError(
                    f"{corpus} k={k_str} count {per_corpus_k[corpus][k_str]} != {k_info['outside']}"
                )
    if len(all_rows) != ref_counts["outside_total"]:
        raise AssertionError(f"Total outside count {len(all_rows)} != {ref_counts['outside_total']}")

    # 2. Verify every row's stored text on disk matches sha256 and limit
    disk_checked = 0
    verified_shas: set[str] = set()
    for row in all_rows:
        sha = row["sha256"]
        if sha not in verified_shas:
            p = out_dir / "r5_texts" / sha[:2] / f"{sha}.json"
            if not p.exists():
                raise AssertionError(f"Missing stored text file {p}")
            txt = json.loads(p.read_text(encoding="utf-8"))["text"]
            if sha256_text(txt) != sha:
                raise AssertionError(f"SHA mismatch on disk for {sha}")
            verified_shas.add(sha)
            disk_checked += 1
        if row["embedding_tokens"] > EMBED_MAX_LEN:
            raise AssertionError(f"Token limit violation for {row['run_key']} k={row['k']}")

    # 3. Aggregate tokens, cuts, and extremes
    tokens_by_corpus = Counter()
    tokens_by_corpus_k: dict[str, Counter] = defaultdict(Counter)
    cuts_by_corpus: dict[str, Counter] = defaultdict(Counter)
    cuts_total = Counter()

    for row in all_rows:
        c = row["corpus"]
        k_str = str(row["k"])
        tok = row["embedding_tokens"]
        cc = row["cut_counters"]

        tokens_by_corpus[c] += tok
        tokens_by_corpus_k[c][k_str] += tok

        for target in (cuts_by_corpus[c], cuts_total):
            target["views"] += 1
            target["request_cut_views"] += cc["request_cut"]
            target["request_chars_removed"] += cc["request_chars_removed"]
            target["window_cut_views"] += cc["window_cut"]
            target["events_dropped"] += cc["events_dropped"]
            target["views_with_tool_caps"] += int(cc["tool_outputs_capped"] > 0)
            target["tool_outputs_capped"] += cc["tool_outputs_capped"]
            target["tool_chars_removed"] += cc["tool_chars_removed"]
            target["orphan_first_result_views"] += cc["orphan_first_result"]

    def _extreme_info(row: dict) -> dict:
        return {
            "corpus": row["corpus"],
            "source": row["source"],
            "run_key": row["run_key"],
            "k": row["k"],
            "sha256": row["sha256"],
            "embedding_tokens": row["embedding_tokens"],
            "input_limit": EMBED_MAX_LEN,
            "headroom_tokens": EMBED_MAX_LEN - row["embedding_tokens"],
            "cut_counters": row["cut_counters"],
        }

    largest_overall = max(all_rows, key=lambda r: (r["embedding_tokens"], r["run_key"], str(r["k"])))
    shortest_overall = min(all_rows, key=lambda r: (r["embedding_tokens"], r["run_key"], str(r["k"])))
    largest_by_corpus = {
        c: _extreme_info(max((r for r in all_rows if r["corpus"] == c), key=lambda r: r["embedding_tokens"]))
        for c in (SWEGYM, TAUBENCH)
    }

    return {
        "schema": 1,
        "board_version": board_version,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "embedding_model": {
            "key": EMBED_KEY,
            "model_id": EMBED_MODEL_ID,
            "revision": EMBED_REVISION,
            "input_limit": EMBED_MAX_LEN,
            "output_allowance": 0,
            "eos_appended": True,
        },
        "counts": {
            "swegym_runs": swegym_runs if swegym_runs is not None else len({r["run_key"] for r in all_rows if r["corpus"] == SWEGYM}),
            "taubench_runs": 4196,
            "swegym_texts": sum(per_corpus_k[SWEGYM].values()),
            "taubench_texts": sum(per_corpus_k[TAUBENCH].values()),
            "total_texts": len(all_rows),
            "per_corpus_k": {
                c: {k_str: per_corpus_k[c][k_str] for k_str in [str(k) for k in KS] + [POST]}
                for c in (SWEGYM, TAUBENCH)
            },
            "matches_r5_fit_counts": True,
        },
        "store": {
            "distinct_sha256": len(store.shas),
            "files_written": store.written,
            "files_reused": store.reused,
            "bytes_written": store.bytes_written,
            "disk_sha256_verified": disk_checked,
        },
        "tokens": {
            "total": sum(tokens_by_corpus.values()),
            "by_corpus": dict(tokens_by_corpus),
            "by_corpus_k": {
                c: {k_str: tokens_by_corpus_k[c][k_str] for k_str in [str(k) for k in KS] + [POST]}
                for c in (SWEGYM, TAUBENCH)
            },
        },
        "cuts": {
            "total": dict(cuts_total),
            "by_corpus": {c: dict(v) for c, v in cuts_by_corpus.items()},
        },
        "fit": {
            "all_texts_fit": True,
            "violations": 0,
            "largest_overall": _extreme_info(largest_overall),
            "shortest_overall": _extreme_info(shortest_overall),
            "largest_by_corpus": largest_by_corpus,
        },
        "leak_checks": diag_by_corpus,
        "tokenizer_provenance": tokenizer_provenance()[EMBED_KEY],
        "build_seconds": round(elapsed_s, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board-version", default=None, choices=(SWEGYM_BALANCED,),
                    help="SWE-Gym board version (only 'balanced', the default).")
    ap.add_argument("--r5-dir", type=Path, required=True,
                    help="Directory holding swegym_r5_draw.json and r5_fit_counts.json.")
    ap.add_argument("--out", required=True,
                    help="Output directory for r5_texts/, r5_texts_index.jsonl, r5_texts_summary.json.")
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()

    version = swegym_version(args.board_version)
    out_dir = Path(args.out).resolve()
    r5_dir = Path(args.r5_dir).resolve()

    draw_path = r5_dir / "swegym_r5_draw.json"
    fit_counts_path = r5_dir / "r5_fit_counts.json"
    expected_drawn = EXPECTED_SWEGYM_POOL_COUNTS[version]["drawn_runs"]

    out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    t0 = time.time()

    boards = load_boards(swegym_version=version)
    log(f"Loading SWE-Gym R5 draw (board={version}, expected {expected_drawn} runs) and tau-bench outside pool (4,196 runs)...")
    sw_items = load_swegym_drawn_runs(boards[SWEGYM], draw_path=draw_path, expected_drawn=expected_drawn)
    tau_items = load_taubench_outside_runs(boards[TAUBENCH])
    log(f"Loaded {len(sw_items)} SWE-Gym runs and {len(tau_items)} tau-bench runs in {time.time() - t0:.1f}s")

    embed_tk = Tk(EMBED_KEY, get_tok(EMBED_KEY), EMBED_MAX_LEN, 0)
    ctx = FitContext(chat=(), embed=embed_tk)
    renderer = Renderer(ctx)
    store = TextStore(out_dir)

    all_rows: list[dict] = []
    diag_by_corpus: dict[str, dict] = {}
    for corpus, items in ((SWEGYM, sw_items), (TAUBENCH, tau_items)):
        log(f"Rendering {corpus}...")
        rows, diag = process_corpus(corpus, items, renderer, store, args.chunk, log)
        all_rows.extend(rows)
        diag_by_corpus[corpus] = diag

    index_path = out_dir / "r5_texts_index.jsonl"
    with open(index_path, "w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(canonical_json(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    summary = summarize_and_verify(
        all_rows,
        store,
        diag_by_corpus,
        out_dir,
        time.time() - t0,
        fit_counts_path=fit_counts_path,
        swegym_runs=len(sw_items),
        board_version=version,
    )
    summary_path = out_dir / "r5_texts_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    log("Summary:")
    log(json.dumps(
        {
            "counts": summary["counts"],
            "store": summary["store"],
            "tokens_total": summary["tokens"]["total"],
            "tokens_by_corpus": summary["tokens"]["by_corpus"],
            "cuts_total": summary["cuts"]["total"],
            "largest_overall": summary["fit"]["largest_overall"],
            "build_seconds": summary["build_seconds"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
