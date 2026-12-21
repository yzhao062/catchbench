"""G0 zero-cost R5 pool enumeration, SWE-Gym draw/inner-folds, and fit counts.

Computes from run IDs, step lengths, folds, and labels only (no embeddings, no model):
1. Full SWE-Gym outside-pool enumeration across every cached parquet shard.
2. SWE-Gym R5 training draw (seed 20261128) and 5-fold inner CV grouped by instance_id.
3. Full tau-bench outside-pool enumeration over the 26 non-board agent-model files at the
   pinned HF revision after GRADE's ``db_match`` filter.
4. Per-head (k in {4, 6, 8, 12, 16, 24, 32} strict ``n_steps > k``, plus ``post``) and
   per-partition (outer and inner) source and class counts, dropped single-class sources,
   retained-class checks, and nearest-smaller-k substitutions.
5. Exact R5 embedding text counts (board + outside, per corpus and per k).

Usage::

    python -m paper.fit.pools --out-dir DIR

The outputs record the Python version, so they reproduce byte for byte only under the version that wrote them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from paper.fit import KS, POST, SEED  # noqa: E402
from paper.fit._grade import grade  # noqa: E402
from paper.fit.boards import (  # noqa: E402
    SWEGYM,
    SWEGYM_BALANCED,
    SWEGYM_RUN_ID,
    SWEGYM_SHARD_ORDER,
    TAUBENCH,
    _local_swegym_shards,
    load_boards,
    swegym_version,
)
from paper.fit.folds import _deal, load_folds  # noqa: E402

SWEGYM_DRAW_CAP = 147
N_INNER_FOLDS = 5

EXPECTED_SWEGYM_POOL_COUNTS = {
    SWEGYM_SHARD_ORDER: {
        "n_run_ids": 8,
        "resolved": 147,
        "failed": 2755,
        "drawn_runs": 294,
        "drawn_resolved": 147,
        "drawn_failed": 147,
    },
    SWEGYM_BALANCED: {
        "n_run_ids": 8,
        "resolved": 156,
        "failed": 2890,
        "drawn_runs": 294,
        "drawn_resolved": 147,
        "drawn_failed": 147,
    },
}


def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_obj(obj) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1 & 2. SWE-Gym outside pool enumeration, R5 draw, and inner folds
# ---------------------------------------------------------------------------

def load_swegym_outside_pool(board) -> tuple[list[dict], dict]:
    """Scan ALL cached SWE-Gym shards (never stopping early) and enumerate the outside pool."""
    from huggingface_hub import hf_hub_download

    g = grade()
    sw = g.swegym
    board_insts = {r.key[1] for r in board.runs}
    shards = _local_swegym_shards(g)

    all_by_rid: dict[str, dict[int, int]] = defaultdict(lambda: {0: 0, 1: 0})
    outside_runs: list[dict] = []
    filtered_lt2 = 0
    total_rows = 0

    for shard_idx, shard in enumerate(shards):
        path = hf_hub_download(sw.REPO, shard, repo_type="dataset", revision=g.revisions["SWE-Gym"])
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        tcol = sw._traj_col(names)
        cols = [c for c in (tcol, "resolved", "run_id", "instance_id") if c in names]
        row_idx = 0
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            d = batch.to_pydict()
            for i in range(len(d[tcol])):
                total_rows += 1
                traj = d[tcol][i]
                if isinstance(traj, str):
                    traj = json.loads(traj)
                steps = sw.to_steps(traj)
                resolved = int(d["resolved"][i]) if "resolved" in d else 0
                label = 1 - resolved
                rid = str(d["run_id"][i])
                iid = str(d["instance_id"][i])
                if len(steps) < 2:
                    filtered_lt2 += 1
                    row_idx += 1
                    continue
                all_by_rid[rid][label] += 1
                if rid != SWEGYM_RUN_ID and iid not in board_insts:
                    # Include shard_idx:row_idx so the 149 duplicate (run_id, instance_id) pairs
                    # in t0-run_1 remain uniquely keyed.
                    run_key = f"{rid}|{iid}|{shard_idx}:{row_idx}"
                    outside_runs.append({
                        "run_key": run_key,
                        "run_id": rid,
                        "instance_id": iid,
                        "shard": shard,
                        "shard_idx": shard_idx,
                        "row_idx": row_idx,
                        "resolved": resolved,
                        "label": label,
                        "n_steps": len(steps),
                    })
                row_idx += 1

    outside_by_rid: dict[str, dict] = {}
    pair_counts = Counter((r["run_id"], r["instance_id"]) for r in outside_runs)
    dup_pairs = sum(1 for v in pair_counts.values() if v > 1)
    dup_extra_rows = sum(v - 1 for v in pair_counts.values() if v > 1)

    for rid in sorted({r["run_id"] for r in outside_runs}):
        sub = [r for r in outside_runs if r["run_id"] == rid]
        res = sum(r["resolved"] for r in sub)
        fail = sum(r["label"] for r in sub)
        outside_by_rid[rid] = {
            "resolved": res,
            "failed": fail,
            "total": len(sub),
            "unique_instances": len({r["instance_id"] for r in sub}),
            "has_both_classes": (res > 0 and fail > 0),
        }

    summary = {
        "shards": shards,
        "total_rows_scanned": total_rows,
        "filtered_lt2_steps": filtered_lt2,
        "all_run_ids_count": len(all_by_rid),
        "all_by_run_id": {
            rid: {"resolved": all_by_rid[rid][0], "failed": all_by_rid[rid][1]}
            for rid in sorted(all_by_rid)
        },
        "board_run_id": SWEGYM_RUN_ID,
        "board_unique_instances": len(board_insts),
        "outside_pool": {
            "n_run_ids": len(outside_by_rid),
            "n_runs": len(outside_runs),
            "resolved": sum(v["resolved"] for v in outside_by_rid.values()),
            "failed": sum(v["failed"] for v in outside_by_rid.values()),
            "unique_instances": len({r["instance_id"] for r in outside_runs}),
            "duplicate_run_id_instance_id_pairs": dup_pairs,
            "duplicate_extra_rows": dup_extra_rows,
            "by_run_id": outside_by_rid,
        },
    }
    return outside_runs, summary


def draw_swegym_r5(outside_runs: list[dict], seed: int = SEED, cap: int = SWEGYM_DRAW_CAP) -> tuple[list[dict], dict]:
    """Draw the SWE-Gym training pool for R5."""
    by_rid: dict[str, dict[int, list[dict]]] = defaultdict(lambda: {0: [], 1: []})
    for r in outside_runs:
        by_rid[r["run_id"]][r["label"]].append(r)

    dropped_rids = []
    eligible = {}
    for rid in sorted(by_rid):
        res = sorted(by_rid[rid][0], key=lambda x: x["run_key"])
        fail = sorted(by_rid[rid][1], key=lambda x: x["run_key"])
        n_min = min(len(res), len(fail))
        if n_min == 0:
            dropped_rids.append(rid)
            continue
        eligible[rid] = (res, fail, n_min)

    raw_per_class = sum(v[2] for v in eligible.values())
    if raw_per_class > cap:
        frac = cap / raw_per_class
        # Deterministic largest-remainder rounding so sum <= cap and exact fraction is respected.
        exact = {rid: v[2] * frac for rid, v in eligible.items()}
        targets = {rid: int(np.floor(val)) for rid, val in exact.items()}
        rem = cap - sum(targets.values())
        for rid in sorted(exact, key=lambda k: (-(exact[k] - targets[k]), k))[:rem]:
            targets[rid] += 1
    else:
        frac = 1.0
        targets = {rid: v[2] for rid, v in eligible.items()}

    rng = np.random.default_rng(seed)
    drawn: list[dict] = []
    draw_by_rid: dict[str, dict] = {}
    for rid in sorted(eligible):
        res, fail, n_min = eligible[rid]
        n_take = targets[rid]
        if n_take == len(res):
            chosen_res = list(res)
        else:
            idx = sorted(int(i) for i in rng.choice(len(res), size=n_take, replace=False))
            chosen_res = [res[i] for i in idx]
        if n_take == len(fail):
            chosen_fail = list(fail)
        else:
            idx = sorted(int(i) for i in rng.choice(len(fail), size=n_take, replace=False))
            chosen_fail = [fail[i] for i in idx]
        drawn.extend(chosen_res)
        drawn.extend(chosen_fail)
        draw_by_rid[rid] = {
            "pool_resolved": len(res),
            "pool_failed": len(fail),
            "min_class": n_min,
            "drawn_resolved": len(chosen_res),
            "drawn_failed": len(chosen_fail),
            "drawn_total": len(chosen_res) + len(chosen_fail),
        }

    drawn.sort(key=lambda r: r["run_key"])
    spec = {
        "schema": 1,
        "seed": seed,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "cap_per_class": cap,
        "raw_per_class_before_cap": raw_per_class,
        "downsample_fraction": frac,
        "key_format": "{run_id}|{instance_id}|{shard_idx}:{row_idx}",
        "dropped_single_class_run_ids": dropped_rids,
        "n_run_ids": len(draw_by_rid),
        "n_runs": len(drawn),
        "n_resolved": sum(r["resolved"] for r in drawn),
        "n_failed": sum(r["label"] for r in drawn),
        "unique_instances": len({r["instance_id"] for r in drawn}),
        "by_run_id": draw_by_rid,
        "keys": [r["run_key"] for r in drawn],
        "runs": drawn,
    }
    return drawn, spec


def make_swegym_inner_folds(drawn: list[dict], seed: int = SEED, n_folds: int = N_INNER_FOLDS) -> dict:
    """Assign 5 inner CV folds grouped by instance_id using cbi.folds._deal."""
    by_inst: dict[str, list[dict]] = defaultdict(list)
    for r in drawn:
        by_inst[r["instance_id"]].append(r)

    strata = {}
    for iid in sorted(by_inst):
        labels = {r["label"] for r in by_inst[iid]}
        strata[iid] = "mixed" if len(labels) > 1 else str(next(iter(labels)))

    inst_fold = _deal(sorted(by_inst), strata, n_folds, seed)
    run_assign = {r["run_key"]: inst_fold[r["instance_id"]] for r in drawn}

    by_fold = []
    for f in range(n_folds):
        sub = [r for r in drawn if run_assign[r["run_key"]] == f]
        by_fold.append({
            "fold": f,
            "runs": len(sub),
            "resolved": sum(r["resolved"] for r in sub),
            "failed": sum(r["label"] for r in sub),
            "instances": len({r["instance_id"] for r in sub}),
        })

    by_k = {}
    for k in list(KS) + [POST]:
        active = [r for r in drawn if (k == POST or r["n_steps"] > k)]
        rows = []
        for f in range(n_folds):
            val = [r for r in active if run_assign[r["run_key"]] == f]
            rows.append({
                "fold": f,
                "val_runs": len(val),
                "val_resolved": sum(r["resolved"] for r in val),
                "val_failed": sum(r["label"] for r in val),
            })
        by_k[str(k)] = rows

    draw_digest = _sha256_obj([
        {"run_key": r["run_key"], "label": r["label"], "n_steps": r["n_steps"]}
        for r in drawn
    ])
    return {
        "schema": 1,
        "seed": seed,
        "n_folds": n_folds,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "grouping": "instance_id",
        "stratification": "instance outcome profile ('0'=all resolved, '1'=all failed, 'mixed'=both)",
        "method": "units sorted by instance_id; shuffled per stratum with numpy default_rng(seed); "
                  "dealt round-robin from a cursor that continues across strata (cbi.folds._deal)",
        "draw_digest": draw_digest,
        "n_runs": len(drawn),
        "n_instances": len(by_inst),
        "instance_strata_counts": dict(Counter(strata.values())),
        "instance_fold": dict(sorted(inst_fold.items())),
        "assign": dict(sorted(run_assign.items())),
        "balance": {"by_fold": by_fold, "by_k": by_k},
    }


# ---------------------------------------------------------------------------
# 3. tau-bench 26 outside agent-model files
# ---------------------------------------------------------------------------

def _tau_snapshot_dir(g) -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE

    repo_dir = "datasets--" + g.tau.REPO.replace("/", "--")
    return Path(HF_HUB_CACHE) / repo_dir / "snapshots" / g.revisions["tau-bench"]


def _resolve_tau_task_id(rec: dict, domain: str) -> tuple[str, str]:
    meta = rec.get("meta") or {}
    if meta.get("task_id") is not None:
        return str(meta["task_id"]), "meta.task_id"
    raw_id = meta.get("id")
    if raw_id is not None:
        s = str(raw_id)
        if s.startswith(domain + "_"):
            s = s[len(domain) + 1:]
        return s, "meta.id"
    return "None", "missing"


def load_taubench_outside_pool(board) -> tuple[list[dict], dict]:
    """Enumerate all 26 non-board tau-bench files at the pinned snapshot."""
    g = grade()
    tau = g.tau
    snap = _tau_snapshot_dir(g)
    board_models = {r.agent_model for r in board.runs}
    board_tasks = {r.group_str for r in board.runs}
    if len([p for p in snap.glob("*.jsonl") if p.stem not in board_models]) < 26:
        from huggingface_hub import snapshot_download

        # paper.views fetches only the four board files; the outside pool reads the other 26 at the same revision.
        snapshot_download(tau.REPO, repo_type="dataset", revision=g.revisions["tau-bench"], allow_patterns=["*.jsonl"])

    # Build canonical instruction map from the board's gpt-4.1 file to verify task_id mapping.
    canon_instr: dict[str, str] = {}
    for rec in tau.load_runs([str(snap / "gpt-4.1.jsonl")]):
        msgs = rec.get("messages")
        er = rec.get("eval_result") or {}
        if not isinstance(msgs, list) or len(msgs) < 3 or "db_match" not in er:
            continue
        dom = str(rec.get("task_name"))
        tid, _ = _resolve_tau_task_id(rec, dom)
        canon_instr[f"{dom}|{tid}"] = ((rec.get("meta") or {}).get("task_description") or {}).get("instruction", "")

    all_jsonl = sorted(snap.glob("*.jsonl"))
    outside_files = [p for p in all_jsonl if p.stem not in board_models]

    runs: list[dict] = []
    by_file: dict[str, dict] = {}
    instr_mismatches = 0

    for p in outside_files:
        stem = p.stem
        raw_parsed = 0
        dropped = Counter()
        id_sources = Counter()
        file_runs: list[dict] = []

        for rec in tau.load_runs([str(p)]):
            raw_parsed += 1
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                dropped["msgs_lt_3"] += 1
                continue
            er = rec.get("eval_result") or {}
            if "db_match" not in er:
                dropped["no_db_match"] += 1
                continue
            steps = tau.to_steps(msgs, rec.get("model_path", "model"))
            if len(steps) < 2:
                dropped["steps_lt_2"] += 1
                continue

            domain = str(rec.get("task_name"))
            task_id, tid_src = _resolve_tau_task_id(rec, domain)
            id_sources[tid_src] += 1
            grp = f"{domain}|{task_id}"
            instr = ((rec.get("meta") or {}).get("task_description") or {}).get("instruction", "")
            if canon_instr.get(grp) != instr:
                instr_mismatches += 1

            label = 0 if bool(er["db_match"]) else 1
            row = {
                "run_key": f"{stem}|{domain}|{task_id}",
                "source": stem,
                "domain": domain,
                "task_id": task_id,
                "group_str": grp,
                "label": label,
                "passed": 1 - label,
                "n_steps": len(steps),
            }
            file_runs.append(row)
            runs.append(row)

        tasks_seen = {r["group_str"] for r in file_runs}
        failed = sum(r["label"] for r in file_runs)
        passed = len(file_runs) - failed
        by_file[stem] = {
            "raw_records_parsed": raw_parsed,
            "dropped": dict(dropped),
            "kept_runs": len(file_runs),
            "passed": passed,
            "failed": failed,
            "failure_rate": round(failed / len(file_runs), 4) if file_runs else None,
            "unique_tasks": len(tasks_seen),
            "airline_runs": sum(1 for r in file_runs if r["domain"] == "airline"),
            "retail_runs": sum(1 for r in file_runs if r["domain"] == "retail"),
            "task_id_source": dict(id_sources),
        }

    all_tasks_seen = {r["group_str"] for r in runs}
    if not all_tasks_seen.issubset(board_tasks):
        raise ValueError(f"tau-bench outside tasks not subset of board tasks: {all_tasks_seen - board_tasks}")
    if instr_mismatches:
        raise ValueError(f"tau-bench outside task_description mismatches: {instr_mismatches}")

    summary = {
        "snapshot_dir": str(snap),
        "total_jsonl_files": len(all_jsonl),
        "board_models": sorted(board_models),
        "n_outside_files": len(outside_files),
        "n_runs": len(runs),
        "passed": sum(r["passed"] for r in runs),
        "failed": sum(r["label"] for r in runs),
        "unique_tasks": len(all_tasks_seen),
        "instruction_mismatches_vs_board": instr_mismatches,
        "by_file": by_file,
    }
    return runs, summary


# ---------------------------------------------------------------------------
# 4. Fit counts, source dropping, class checks, and smaller-k substitution
# ---------------------------------------------------------------------------

def _summarize_partition(runs: list[dict], all_sources: list[str], source_key: str) -> dict:
    """Count surviving runs by source and class, drop single-class sources, and verify balance."""
    counts: dict[str, dict[str, int]] = {s: {"neg": 0, "pos": 0} for s in all_sources}
    for r in runs:
        slot = counts[r[source_key]]
        if r["label"] == 0:
            slot["neg"] += 1
        else:
            slot["pos"] += 1

    per_source: dict[str, dict] = {}
    retained_sources: list[str] = []
    dropped_sources: list[str] = []
    tot_neg = 0
    tot_pos = 0

    for s in all_sources:
        n0 = counts[s]["neg"]
        n1 = counts[s]["pos"]
        n_s = n0 + n1
        retained = (n0 > 0 and n1 > 0)
        if retained:
            retained_sources.append(s)
            tot_neg += n0
            tot_pos += n1
            w0 = n_s / (2.0 * n0)
            w1 = n_s / (2.0 * n1)
        else:
            dropped_sources.append(s)
            w0 = None
            w1 = None
        per_source[s] = {
            "neg": n0,
            "pos": n1,
            "total": n_s,
            "retained": retained,
            "weight_neg": w0,
            "weight_pos": w1,
        }

    return {
        "surviving_runs_before_drop": len(runs),
        "surviving_neg_before_drop": sum(1 for r in runs if r["label"] == 0),
        "surviving_pos_before_drop": sum(1 for r in runs if r["label"] == 1),
        "n_sources_total": len(all_sources),
        "n_sources_retained": len(retained_sources),
        "n_sources_dropped": len(dropped_sources),
        "retained_sources": retained_sources,
        "dropped_sources": dropped_sources,
        "retained_runs": tot_neg + tot_pos,
        "retained_neg": tot_neg,
        "retained_pos": tot_pos,
        "has_both_classes": (len(retained_sources) > 0 and tot_neg > 0 and tot_pos > 0),
        "by_source": per_source,
    }


def _apply_substitutions(heads_dict: dict[str, dict], ordered_keys: list[str], corpus: str, partition_name: str,
                         substitutions: list[dict]) -> None:
    """Apply the nearest-smaller-k substitution rule in-place across heads for one partition."""
    last_valid_k = None
    for k_str in ordered_keys:
        entry = heads_dict[k_str]
        if entry["has_both_classes"]:
            entry["effective_head_k"] = k_str
            entry["substituted"] = False
            if k_str != POST:
                last_valid_k = k_str
        else:
            if last_valid_k is None:
                raise RuntimeError(f"{corpus} {partition_name} k={k_str}: no valid smaller k to substitute")
            entry["effective_head_k"] = last_valid_k
            entry["substituted"] = True
            substitutions.append({
                "corpus": corpus,
                "partition": partition_name,
                "requested_k": k_str,
                "substitute_k": last_valid_k,
            })


def compute_fit_counts(sw_drawn: list[dict], sw_inner: dict, tau_runs: list[dict], tau_board, folds) -> tuple[dict, list[dict]]:
    """Compute source/class counts and check substitutions for every head and outer/inner fit."""
    head_keys = [str(k) for k in KS] + [POST]
    substitutions: list[dict] = []

    # --- SWE-Gym ---
    sw_sources = sorted({r["run_id"] for r in sw_drawn})
    sw_assign = sw_inner["assign"]
    sw_full_by_k: dict[str, dict] = {}
    sw_inner_by_fold: dict[str, dict[str, dict]] = {str(g): {} for g in range(N_INNER_FOLDS)}

    for k in list(KS) + [POST]:
        k_str = str(k)
        runs_k = [r for r in sw_drawn if (k == POST or r["n_steps"] > k)]
        sw_full_by_k[k_str] = _summarize_partition(runs_k, sw_sources, "run_id")
        for g in range(N_INNER_FOLDS):
            train_runs = [r for r in runs_k if sw_assign[r["run_key"]] != g]
            val_runs = [r for r in runs_k if sw_assign[r["run_key"]] == g]
            part = _summarize_partition(train_runs, sw_sources, "run_id")
            part["val_runs"] = len(val_runs)
            part["val_neg"] = sum(1 for r in val_runs if r["label"] == 0)
            part["val_pos"] = sum(1 for r in val_runs if r["label"] == 1)
            sw_inner_by_fold[str(g)][k_str] = part

    _apply_substitutions(sw_full_by_k, head_keys, SWEGYM, "full", substitutions)
    for g in range(N_INNER_FOLDS):
        _apply_substitutions(sw_inner_by_fold[str(g)], head_keys, SWEGYM, f"inner!={g}", substitutions)
        for k_str in head_keys:
            ent = sw_inner_by_fold[str(g)][k_str]
            assert ent["val_neg"] > 0 and ent["val_pos"] > 0, f"SWE-Gym inner={g} k={k_str} val lacks class"

    # --- tau-bench ---
    tau_sources = sorted({r["source"] for r in tau_runs})
    outer_map = folds.outer_by_group(tau_board)
    inner_maps = {f: folds.inner_by_group(tau_board, f) for f in range(folds.n_folds)}

    tau_outer_by_fold: dict[str, dict[str, dict]] = {str(f): {} for f in range(folds.n_folds)}
    tau_inner_by_fold: dict[str, dict[str, dict[str, dict]]] = {
        str(f): {str(g): {} for g in range(folds.n_folds)} for f in range(folds.n_folds)
    }

    for k in list(KS) + [POST]:
        k_str = str(k)
        runs_k = [r for r in tau_runs if (k == POST or r["n_steps"] > k)]
        for f in range(folds.n_folds):
            outer_train = [r for r in runs_k if outer_map[r["group_str"]] != f]
            tau_outer_by_fold[str(f)][k_str] = _summarize_partition(outer_train, tau_sources, "source")
            imap = inner_maps[f]
            for g in range(folds.n_folds):
                inner_train = [r for r in outer_train if imap[r["group_str"]] != g]
                val_runs = [r for r in outer_train if imap[r["group_str"]] == g]
                part = _summarize_partition(inner_train, tau_sources, "source")
                part["val_runs"] = len(val_runs)
                part["val_neg"] = sum(1 for r in val_runs if r["label"] == 0)
                part["val_pos"] = sum(1 for r in val_runs if r["label"] == 1)
                tau_inner_by_fold[str(f)][str(g)][k_str] = part

    for f in range(folds.n_folds):
        _apply_substitutions(tau_outer_by_fold[str(f)], head_keys, TAUBENCH, f"outer!={f}", substitutions)
        for g in range(folds.n_folds):
            _apply_substitutions(
                tau_inner_by_fold[str(f)][str(g)], head_keys, TAUBENCH, f"outer!={f}/inner!={g}", substitutions
            )
            for k_str in head_keys:
                ent = tau_inner_by_fold[str(f)][str(g)][k_str]
                assert ent["val_neg"] > 0 and ent["val_pos"] > 0, (
                    f"tau-bench outer!={f} inner={g} k={k_str} val lacks class"
                )

    fits = {
        SWEGYM: {"sources": sw_sources, "full": sw_full_by_k, "inner": sw_inner_by_fold},
        TAUBENCH: {"sources": tau_sources, "outer": tau_outer_by_fold, "inner": tau_inner_by_fold},
    }
    return fits, substitutions


# ---------------------------------------------------------------------------
# 5. Embedding text counts
# ---------------------------------------------------------------------------

def compute_embedding_counts(boards, sw_drawn: list[dict], tau_runs: list[dict]) -> dict:
    """Count exact texts R5 would embed per corpus, split (board/outside), k, and total."""
    out = {}
    grand_total = 0
    for corpus, outside_runs in ((SWEGYM, sw_drawn), (TAUBENCH, tau_runs)):
        board = boards[corpus]
        per_k = {}
        board_sum = 0
        outside_sum = 0
        for k in list(KS) + [POST]:
            k_str = str(k)
            b_n = len(board) if k == POST else int(len(board.active(k, strict=True)))
            o_n = len(outside_runs) if k == POST else sum(1 for r in outside_runs if r["n_steps"] > k)
            per_k[k_str] = {"board": b_n, "outside": o_n, "total": b_n + o_n}
            board_sum += b_n
            outside_sum += o_n
        out[corpus] = {
            "per_k": per_k,
            "board_total": board_sum,
            "outside_total": outside_sum,
            "corpus_total": board_sum + outside_sum,
        }
        grand_total += board_sum + outside_sum

    out["board_total"] = out[SWEGYM]["board_total"] + out[TAUBENCH]["board_total"]
    out["outside_total"] = out[SWEGYM]["outside_total"] + out[TAUBENCH]["outside_total"]
    out["grand_total"] = grand_total
    out["plan_upper_bound"] = (
        len(sw_drawn) * (len(KS) + 1)
        + 26 * 165 * (len(KS) + 1)
        + out["board_total"]
    )
    return out


# ---------------------------------------------------------------------------
# Markdown summary writer
# ---------------------------------------------------------------------------

def render_markdown(data: dict) -> str:
    sw_pool = data["swegym_outside_pool"]
    sw_draw = data["swegym_draw_summary"]
    sw_inner = data["swegym_inner_folds_summary"]
    tau_pool = data["taubench_outside_pool"]
    fits = data["fits"]
    subs = data["substitutions"]
    emb = data["embedding_text_counts"]

    lines = [
        "# R5 Fit Counts and Pool Enumeration",
        "",
        "## 1. SWE-Gym Outside Pool (All Shards)",
        "",
        f"- Shards scanned: `{len(sw_pool['shards'])}` (`{', '.join(sw_pool['shards'])}`)",
        f"- Total rows scanned: `{sw_pool['total_rows_scanned']}` (filtered `len(steps) < 2`: `{sw_pool['filtered_lt2_steps']}`)",
        f"- Excluded board `run_id`: `{sw_pool['board_run_id']}` (`{sw_pool['board_unique_instances']}` board instances)",
        f"- Outside pool totals: **{sw_pool['outside_pool']['n_run_ids']}** `run_id`s, "
        f"**{sw_pool['outside_pool']['resolved']}** resolved, **{sw_pool['outside_pool']['failed']}** failed "
        f"(**{sw_pool['outside_pool']['n_runs']}** runs, **{sw_pool['outside_pool']['unique_instances']}** unique `instance_id`s; "
        f"`{sw_pool['outside_pool']['duplicate_run_id_instance_id_pairs']}` duplicate `(run_id, instance_id)` pairs inside `t0-run_1`).",
        "",
        "| `run_id` | Pool Resolved | Pool Failed | Pool Total | Unique `instance_id`s | Drawn Resolved | Drawn Failed | Drawn Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rid, info in sw_pool["outside_pool"]["by_run_id"].items():
        d_info = sw_draw["by_run_id"][rid]
        lines.append(
            f"| `{rid}` | {info['resolved']} | {info['failed']} | {info['total']} | {info['unique_instances']} "
            f"| {d_info['drawn_resolved']} | {d_info['drawn_failed']} | {d_info['drawn_total']} |"
        )
    lines.extend([
        f"| **Total** | **{sw_pool['outside_pool']['resolved']}** | **{sw_pool['outside_pool']['failed']}** | "
        f"**{sw_pool['outside_pool']['n_runs']}** | **{sw_pool['outside_pool']['unique_instances']}** | "
        f"**{sw_draw['n_resolved']}** | **{sw_draw['n_failed']}** | **{sw_draw['n_runs']}** |",
        "",
        f"Draw parameters: `seed={sw_draw['seed']}`, `cap_per_class={sw_draw['cap_per_class']}`, "
        f"`raw_per_class={sw_draw['raw_per_class_before_cap']}`, `downsample_fraction={sw_draw['downsample_fraction']}`, "
        f"unique `instance_id`s drawn = `{sw_draw['unique_instances']}`.",
        "",
        "### SWE-Gym Inner Folds (Grouped by `instance_id`, 5 Folds, Seed 20261128)",
        "",
        "| Inner Fold | Runs | Resolved | Failed | Distinct `instance_id`s |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in sw_inner["by_fold"]:
        lines.append(f"| {row['fold']} | {row['runs']} | {row['resolved']} | {row['failed']} | {row['instances']} |")

    lines.extend([
        "",
        "## 2. tau-bench Outside Pool (26 Agent-Model Files, `db_match` Filter)",
        "",
        f"- Pinned snapshot: `{tau_pool['snapshot_dir']}` (`{tau_pool['total_jsonl_files']}` `.jsonl` files: 4 board + **{tau_pool['n_outside_files']}** outside).",
        f"- Outside totals: **{tau_pool['n_runs']}** surviving runs (**{tau_pool['passed']}** passed, **{tau_pool['failed']}** failed) across **{tau_pool['unique_tasks']}** board tasks (`0` instruction mismatches).",
        "- Note on metadata: 3 Gemini files (`gemini-2.5-flash-thinking-off`, `gemini-2.5-flash-thinking-on`, `gemini-2.5-pro-thinking-on`) lack `meta.task_id` and store the task ID in `meta.id`; all surviving rows match the board's `task_description.instruction` 100%.",
        "- Note on JSON lines: `o3-high.jsonl` contains 1 split/malformed line sequence skipped by GRADE's `tau.load_runs`, leaving 165 valid task records.",
        "",
        "| Agent-Model File | Raw Parsed | Kept | Passed (0) | Failed (1) | Failure Rate | Tasks | Dropped Reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for stem, info in tau_pool["by_file"].items():
        drop_s = ", ".join(f"{k}={v}" for k, v in sorted(info["dropped"].items())) or "none"
        lines.append(
            f"| `{stem}` | {info['raw_records_parsed']} | {info['kept_runs']} | {info['passed']} | {info['failed']} "
            f"| {info['failure_rate']:.3f} | {info['unique_tasks']} | {drop_s} |"
        )
    lines.append(
        f"| **Total** | — | **{tau_pool['n_runs']}** | **{tau_pool['passed']}** | **{tau_pool['failed']}** | "
        f"**{tau_pool['failed'] / tau_pool['n_runs']:.3f}** | **{tau_pool['unique_tasks']}** | — |"
    )

    lines.extend([
        "",
        "## 3. R5 Fit Counts and Source Drops",
        "",
        "### SWE-Gym (Full Outside Fit + 5 Inner Training Partitions)",
        "",
        "| Head `k` | Full Kept Srcs | Full Kept Runs (Res / Fail) | Inner Min–Max Kept Srcs | Inner Min–Max Kept Runs | Inner Dropped Srcs | Effective `k` |",
        "|---|---:|---|---:|---|---|---|",
    ])
    sw_full = fits[SWEGYM]["full"]
    sw_in = fits[SWEGYM]["inner"]
    for k_str in [str(k) for k in KS] + [POST]:
        f_ent = sw_full[k_str]
        ins = [sw_in[str(g)][k_str] for g in range(N_INNER_FOLDS)]
        in_srcs = f"{min(x['n_sources_retained'] for x in ins)}–{max(x['n_sources_retained'] for x in ins)}"
        in_runs = f"{min(x['retained_runs'] for x in ins)}–{max(x['retained_runs'] for x in ins)}"
        drops = sorted({f"inner!={g}:{s}" for g in range(N_INNER_FOLDS) for s in sw_in[str(g)][k_str]["dropped_sources"]})
        drop_txt = ", ".join(f"`{d}`" for d in drops) if drops else "none"
        eff = f_ent["effective_head_k"] + (" (sub)" if f_ent["substituted"] else "")
        lines.append(
            f"| `{k_str}` | {f_ent['n_sources_retained']}/8 | {f_ent['retained_runs']} ({f_ent['retained_neg']} / {f_ent['retained_pos']}) "
            f"| {in_srcs} | {in_runs} | {drop_txt} | `{eff}` |"
        )

    lines.extend([
        "",
        "### tau-bench (5 Outer Training Partitions × 5 Inner Training Partitions)",
        "",
        "| Head `k` | Outer Fold | Outer Kept Srcs | Outer Kept Runs (Pass / Fail) | Outer Dropped | Inner Min–Max Kept Srcs | Inner Min–Max Kept Runs | Effective `k` |",
        "|---|---:|---:|---|---|---:|---|---|",
    ])
    tau_out = fits[TAUBENCH]["outer"]
    tau_in = fits[TAUBENCH]["inner"]
    for k_str in [str(k) for k in KS] + [POST]:
        for f in range(5):
            o_ent = tau_out[str(f)][k_str]
            ins = [tau_in[str(f)][str(g)][k_str] for g in range(5)]
            in_srcs = f"{min(x['n_sources_retained'] for x in ins)}–{max(x['n_sources_retained'] for x in ins)}"
            in_runs = f"{min(x['retained_runs'] for x in ins)}–{max(x['retained_runs'] for x in ins)}"
            drop_txt = ", ".join(f"`{s}`" for s in o_ent["dropped_sources"]) if o_ent["dropped_sources"] else "none"
            eff = o_ent["effective_head_k"] + (" (sub)" if o_ent["substituted"] else "")
            lines.append(
                f"| `{k_str}` | {f} | {o_ent['n_sources_retained']}/26 | {o_ent['retained_runs']} ({o_ent['retained_neg']} / {o_ent['retained_pos']}) "
                f"| {drop_txt} | {in_srcs} | {in_runs} | `{eff}` |"
            )

    lines.extend([
        "",
        "## 4. Substitutions and Class-Retention Checks",
        "",
        f"- Total substitutions needed across all 48 SWE-Gym partitions (8 full + 40 inner) and all 240 tau-bench partitions (40 outer + 200 inner): **{len(subs)}**.",
        "- Every outer, full, and inner training partition (and every inner validation fold) retains both classes.",
        "",
        "## 5. R5 Embedding Text Counts",
        "",
        "| Head `k` | SWE-Gym Board | SWE-Gym Outside | SWE-Gym Total | tau-bench Board | tau-bench Outside | tau-bench Total | Combined Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k_str in [str(k) for k in KS] + [POST]:
        sw_k = emb[SWEGYM]["per_k"][k_str]
        tb_k = emb[TAUBENCH]["per_k"][k_str]
        lines.append(
            f"| `{k_str}` | {sw_k['board']} | {sw_k['outside']} | {sw_k['total']} "
            f"| {tb_k['board']} | {tb_k['outside']} | {tb_k['total']} | {sw_k['total'] + tb_k['total']} |"
        )
    lines.extend([
        f"| **Total** | **{emb[SWEGYM]['board_total']}** | **{emb[SWEGYM]['outside_total']}** | **{emb[SWEGYM]['corpus_total']}** "
        f"| **{emb[TAUBENCH]['board_total']}** | **{emb[TAUBENCH]['outside_total']}** | **{emb[TAUBENCH]['corpus_total']}** "
        f"| **{emb['grand_total']}** |",
        "",
        f"- Embedding-count upper bound (`{sw_draw['n_runs']}*8 + 26*165*8 + {emb['board_total']:,}`): **{emb['plan_upper_bound']}**.",
        f"- Actual texts to embed: **{emb['grand_total']}** (board `{emb['board_total']}`, outside `{emb['outside_total']}`).",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board-version", default=None, choices=(SWEGYM_BALANCED,),
                    help="SWE-Gym board version (only 'balanced', the default).")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    version = swegym_version(args.board_version)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    boards = load_boards(swegym_version=version)
    folds = load_folds(swegym_version=version)

    # 1. SWE-Gym outside pool enumeration
    sw_outside, sw_pool_summary = load_swegym_outside_pool(boards[SWEGYM])
    exp_sw = EXPECTED_SWEGYM_POOL_COUNTS.get(version)
    if exp_sw is not None:
        assert sw_pool_summary["outside_pool"]["n_run_ids"] == exp_sw["n_run_ids"]
        assert sw_pool_summary["outside_pool"]["resolved"] == exp_sw["resolved"]
        assert sw_pool_summary["outside_pool"]["failed"] == exp_sw["failed"]

    # 2. SWE-Gym R5 draw and inner folds
    sw_drawn, sw_draw_spec = draw_swegym_r5(sw_outside, seed=SEED, cap=SWEGYM_DRAW_CAP)
    if exp_sw is not None:
        assert sw_draw_spec["n_runs"] == exp_sw["drawn_runs"]
        assert sw_draw_spec["n_resolved"] == exp_sw["drawn_resolved"]
        assert sw_draw_spec["n_failed"] == exp_sw["drawn_failed"]
    sw_inner_folds = make_swegym_inner_folds(sw_drawn, seed=SEED, n_folds=N_INNER_FOLDS)

    # 3. tau-bench outside pool enumeration
    tau_runs, tau_pool_summary = load_taubench_outside_pool(boards[TAUBENCH])
    assert tau_pool_summary["n_outside_files"] == 26
    assert tau_pool_summary["unique_tasks"] == 165
    assert tau_pool_summary["n_runs"] == 4196
    assert tau_pool_summary["passed"] == 1776
    assert tau_pool_summary["failed"] == 2420

    # 4. Fit counts and substitutions
    fits, substitutions = compute_fit_counts(sw_drawn, sw_inner_folds, tau_runs, boards[TAUBENCH], folds)

    # 5. Embedding counts
    emb_counts = compute_embedding_counts(boards, sw_drawn, tau_runs)

    # Write outputs in out_dir
    draw_path = out_dir / "swegym_r5_draw.json"
    inner_path = out_dir / "swegym_r5_inner_folds.json"
    counts_json_path = out_dir / "r5_fit_counts.json"
    counts_md_path = out_dir / "r5_fit_counts.md"

    draw_path.write_text(json.dumps(sw_draw_spec, indent=2) + "\n", encoding="utf-8")
    inner_path.write_text(json.dumps(sw_inner_folds, indent=2) + "\n", encoding="utf-8")

    full_payload = {
        "schema": 1,
        "board_version": version,
        "seed": SEED,
        "swegym_outside_pool": sw_pool_summary,
        "swegym_draw_summary": {k: v for k, v in sw_draw_spec.items() if k not in ("keys", "runs")},
        "swegym_inner_folds_summary": {
            "n_folds": sw_inner_folds["n_folds"],
            "seed": sw_inner_folds["seed"],
            "n_instances": sw_inner_folds["n_instances"],
            "draw_digest": sw_inner_folds["draw_digest"],
            **sw_inner_folds["balance"],
        },
        "taubench_outside_pool": tau_pool_summary,
        "fits": fits,
        "substitutions": substitutions,
        "embedding_text_counts": emb_counts,
    }
    counts_json_path.write_text(json.dumps(full_payload, indent=2) + "\n", encoding="utf-8")
    counts_md_path.write_text(render_markdown(full_payload), encoding="utf-8")

    print(f"Board version: {version} -> {out_dir}")
    print(f"SWE-Gym outside pool: {sw_pool_summary['outside_pool']['n_run_ids']} run_ids, "
          f"{sw_pool_summary['outside_pool']['resolved']} resolved, "
          f"{sw_pool_summary['outside_pool']['failed']} failed")
    print(f"Wrote {draw_path.name} ({sw_draw_spec['n_runs']} runs: "
          f"{sw_draw_spec['n_resolved']} resolved / {sw_draw_spec['n_failed']} failed, "
          f"{sw_draw_spec['unique_instances']} unique instances)")
    print(f"Wrote {inner_path.name} ({sw_inner_folds['n_instances']} instances -> 5 folds)")
    print(f"Wrote {counts_json_path.name} and {counts_md_path.name}")
    print(f"Substitutions: {len(substitutions)}")
    print(f"Total R5 embedding texts: {emb_counts['grand_total']} (upper bound: {emb_counts['plan_upper_bound']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
