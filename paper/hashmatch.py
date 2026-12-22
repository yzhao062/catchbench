"""Standalone tau-bench sensitivity check: exact rendered C2 request SHA-256 matching within task.

Compares all within-task mixed (failed vs passed) pairs against the subset whose failed and passed runs
share the exact same rendered ``C2`` ``request_sha256`` from ``paper/data/request_hashes.json.gz``,
for the three frontier judges (``gpt62sol``, ``claudeopus55``, ``gemini4neon``) across ``C2``, ``k=4``,
and ``POST``.

Meaning of the hash
-------------------
In ``paper/views/build.py`` and ``paper/views/render.py``, ``request_sha256`` is the SHA-256 digest of
the canonical JSON (``sort_keys=True, separators=(",", ":"), ensure_ascii=False``) of the OpenAI-format
chat messages sent to the judges (``R3_SYSTEM``, ``R3_USER_PREFIX + text + R3_USER_SUFFIX``). For view
``C2`` (``k=None``), ``text`` contains only ``=== SYSTEM PROMPT ===`` and the fitted
``=== FIRST REQUEST ===``, with no execution record. Matching ``request_sha256`` within a tau-bench
task therefore selects pairs of runs that presented byte-identical rendered request prompts to the
judges (stronger than matching token/character length, though LLM replies themselves remain
non-deterministic). It does *not* hold the agent model fixed: the direction counts expose agent skew.

Scoring and intervals
---------------------
Task-equal weighting (each eligible task contributes weight 1, averaging credit across its eligible
failed-passed pairs), ties credited at 0.5, label 1 = failed. 95% percentile bootstrap intervals resample
the eligible tasks of each subset with replacement within domain (``airline``, ``retail``) for
``N_BOOT = 10_000`` draws (``seed = paper.metrics.SEED``), pairing ``C2``, ``k=4``, ``POST``, and their
differences on the same draw matrix. No model calls and no network access.

Usage:
    PYTHONPATH=src:. python -B -m paper.hashmatch > hashmatch.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from . import metrics
from .a1b import group_rate_reader
from .boards import TAUBENCH, load_boards, load_folds
from .run_r3 import DATA, JUDGES, POST, load_answers

HASHES_PATH = DATA / "request_hashes.json.gz"
LENGTHS_PATH = DATA / "c2_lengths.json"
FRONT = ("gpt62sol", "claudeopus55", "gemini4neon")
VIEWS = ("C2", "k4", "post")
K_EARLY = 4
SEED = metrics.SEED
N_BOOT = metrics.N_BOOT


def load_c2_hashes(path: Path = HASHES_PATH) -> dict[str, str]:
    """Return ``{run_key: request_sha256}`` for all tau-bench ``C2`` (``k=None``) rows."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = json.load(fh)
    out: dict[str, str] = {}
    for corpus, view, k, run_key, sha in rows:
        if corpus != TAUBENCH or view != "C2":
            continue
        if k is not None:
            raise ValueError(f"unexpected k={k!r} for tau-bench C2 row {run_key}")
        if run_key in out:
            raise ValueError(f"duplicate tau-bench C2 hash for {run_key}")
        if not isinstance(sha, str) or not sha:
            raise ValueError(f"missing C2 sha for {run_key}")
        out[run_key] = sha
    return out


def load_c2_lengths(path: Path = LENGTHS_PATH) -> dict[str, tuple[int, int]]:
    """Return ``{run_key: (o200k_base, chars)}`` for tau-bench rows in ``c2_lengths.json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, tuple[int, int]] = {}
    for corpus, run_key, tok, chars in data["rows"]:
        if corpus == TAUBENCH:
            out[run_key] = (int(tok), int(chars))
    return out


def load_frontier_scores(board, judges: tuple[str, ...] = FRONT) -> tuple[dict, dict]:
    """Load ``C2``, ``k=4``, and ``POST`` judge scores and parse statuses on tau-bench."""
    scores: dict[str, dict[str, dict[str, float]]] = {}
    non_ok_status: dict[str, dict[str, dict[str, int]]] = {}
    keys = board.key_strs()
    for name in judges:
        path = JUDGES[name]
        s_full, st_full = load_answers(path, "full")
        s_c2, st_c2 = load_answers(path, "C2")
        view_maps = {
            "C2": (s_c2, st_c2, None),
            "k4": (s_full, st_full, K_EARLY),
            "post": (s_full, st_full, POST),
        }
        scores[name] = {}
        non_ok_status[name] = {}
        for vname, (smap, stmap, k_val) in view_maps.items():
            scores[name][vname] = {}
            bad = collections.Counter()
            for key in keys:
                if (TAUBENCH, k_val, key) not in smap:
                    raise KeyError(f"missing {name} {vname} score for {key}")
                scores[name][vname][key] = float(smap[(TAUBENCH, k_val, key)])
                st = stmap[(TAUBENCH, k_val, key)]
                if st != "ok":
                    bad[str(st)] += 1
            non_ok_status[name][vname] = dict(sorted(bad.items()))
    return scores, non_ok_status


def pair_credit(score_fail: float, score_pass: float) -> float:
    """Concordance credit: 1.0 if failed scores higher, 0.5 on tie, 0.0 otherwise."""
    if not (np.isfinite(score_fail) and np.isfinite(score_pass)):
        raise ValueError("scores must be finite")
    if score_fail > score_pass:
        return 1.0
    if score_fail == score_pass:
        return 0.5
    return 0.0


def build_task_groups(board, c2_hashes: dict[str, str], outer_folds=None) -> list[dict]:
    """Group board runs by ``domain|task_id`` and list all vs exact-SHA mixed (failed, passed) pairs."""
    keys = board.key_strs()
    missing = set(keys) - set(c2_hashes)
    extra = set(c2_hashes) - set(keys)
    if missing or extra:
        raise ValueError(f"C2 hash keys mismatch board (missing={len(missing)}, extra={len(extra)})")

    by_task: dict[str, list[tuple]] = collections.defaultdict(list)
    for i, run in enumerate(board.runs):
        fold = int(outer_folds[i]) if outer_folds is not None else None
        by_task[run.group_str].append((run, c2_hashes[run.key_str], fold))

    tasks = []
    for task_id in sorted(by_task):
        items = sorted(by_task[task_id], key=lambda x: x[0].key_str)
        domains = {r.domain for r, _, _ in items}
        if len(domains) != 1:
            raise ValueError(f"task {task_id} spans domains {domains}")
        domain = next(iter(domains))
        folds_here = sorted({f for _, _, f in items if f is not None})
        fails = [(r, sha) for r, sha, _ in items if r.label == 1]
        passes = [(r, sha) for r, sha, _ in items if r.label == 0]
        all_pairs = [(fr, pr) for fr, _ in fails for pr, _ in passes]
        exact_pairs = [(fr, pr) for fr, fsha in fails for pr, psha in passes if fsha == psha]
        tasks.append({
            "task_id": task_id,
            "domain": domain,
            "outer_folds": folds_here,
            "n_runs": len(items),
            "n_failed": len(fails),
            "n_passed": len(passes),
            "n_distinct_c2_sha": len({sha for _, sha, _ in items}),
            "all_pairs": all_pairs,
            "exact_pairs": exact_pairs,
        })
    return tasks


def direction_summary(pairs: list[tuple]) -> dict:
    """Summarize agent-model direction counts across (failed_run, passed_run) pairs."""
    dir_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    per_model: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"failed": 0, "passed": 0})
    unordered: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(collections.Counter)

    for fr, pr in pairs:
        fm, pm = str(fr.agent_model), str(pr.agent_model)
        dir_counts[(fm, pm)] += 1
        per_model[fm]["failed"] += 1
        per_model[pm]["passed"] += 1
        pair_key = (fm, pm) if fm <= pm else (pm, fm)
        unordered[pair_key][fm] += 1

    models = sorted(per_model)
    ordered_matrix = {
        fm: {pm: int(dir_counts[(fm, pm)]) for pm in models}
        for fm in models
    }
    per_model_out = {
        m: {
            "failed": int(per_model[m]["failed"]),
            "passed": int(per_model[m]["passed"]),
            "total": int(per_model[m]["failed"] + per_model[m]["passed"]),
            "net_failed_minus_passed": int(per_model[m]["failed"] - per_model[m]["passed"]),
        }
        for m in models
    }
    unordered_out = {}
    for m1, m2 in sorted(unordered):
        c1 = int(unordered[(m1, m2)][m1])
        c2 = int(unordered[(m1, m2)][m2])
        unordered_out[f"{m1}|{m2}"] = {
            f"{m1}_failed": c1,
            f"{m2}_failed": c2,
            "total": c1 + c2,
        }

    return {
        "n_pairs": len(pairs),
        "failed_gt_passed": {f"{fm}>{pm}": int(c) for (fm, pm), c in sorted(dir_counts.items())},
        "ordered_matrix": ordered_matrix,
        "per_model": per_model_out,
        "unordered_model_pairs": unordered_out,
    }


def task_weights_within_domain(task_ids: list[str], task_domains: list[str],
                               n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap multiplicity matrix ``W`` (shape ``(n_boot, n_tasks)``) resampling tasks within domain."""
    draws = metrics.BootDraws(task_ids, task_domains, n_boot=n_boot, seed=seed)
    # BootDraws sorts cluster names; reorder columns to match the caller's task_ids order.
    col_of = {name: i for i, name in enumerate(draws.cluster_names)}
    order = np.array([col_of[t] for t in task_ids], dtype=np.int64)
    return draws.W[:, order]


def _bootstrap_task_means(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Weighted mean across resampled tasks for every draw (safe against spurious Accelerate flags)."""
    vals = np.asarray(values, dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError("task values must be finite")
    w = np.asarray(weights, dtype=np.float64)
    denom = w.sum(axis=1)
    if not np.all(denom > 0):
        raise ValueError("bootstrap draw has zero total task weight")
    with np.errstate(all="ignore"):
        draws = (w @ vals) / denom
    if not np.isfinite(draws).all():
        raise FloatingPointError("non-finite bootstrap task mean")
    return draws


def _entry_from_draws(point: float, draws: np.ndarray, null: float) -> dict:
    lo, hi = metrics.percentile_interval(draws, 0.95)
    excludes = bool(lo > null or hi < null)
    out = {
        "point": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_undefined": int(np.isnan(draws).sum()),
    }
    if null == 0.5:
        out["ci_excludes_0_5"] = excludes
    else:
        out["ci_excludes_0"] = excludes
    return out


def _task_credits(pairs: list[tuple], score_map: dict[str, float]) -> tuple[float, int]:
    credits = [pair_credit(score_map[fr.key_str], score_map[pr.key_str]) for fr, pr in pairs]
    ties = sum(1 for c in credits if c == 0.5)
    return float(sum(credits) / len(credits)), ties


def evaluate_subset(tasks: list[dict], pair_field: str, scores: dict,
                    judges: tuple[str, ...] = FRONT,
                    n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Evaluate one subset of eligible tasks using task-equal weighting and within-domain bootstrap."""
    eligible = [t for t in tasks if t[pair_field]]
    if not eligible:
        raise ValueError(f"no eligible tasks for {pair_field!r}")
    task_ids = [t["task_id"] for t in eligible]
    task_domains = [t["domain"] for t in eligible]
    all_pairs = [p for t in eligible for p in t[pair_field]]

    dom_tasks = collections.Counter(task_domains)
    dom_pairs = collections.Counter(t["domain"] for t in eligible for _ in t[pair_field])
    mult = collections.Counter(len(t[pair_field]) for t in eligible)
    n_distinct_sha_dist = collections.Counter(t["n_distinct_c2_sha"] for t in eligible)
    fail_count_dist = collections.Counter(t["n_failed"] for t in eligible)

    weights = task_weights_within_domain(task_ids, task_domains, n_boot=n_boot, seed=seed)

    judge_out = {}
    contrasts = [("post", "k4", "post_minus_k4"), ("post", "C2", "post_minus_C2"),
                 ("k4", "C2", "k4_minus_C2")]
    if "agent_rate" in scores[judges[0]]:
        contrasts.append(("post", "agent_rate", "post_minus_agent_rate"))
    for j in judges:
        task_vecs: dict[str, np.ndarray] = {}
        draw_vecs: dict[str, np.ndarray] = {}
        views_out = {}
        for v in scores[j]:
            smap = scores[j][v]
            vals = np.empty(len(eligible), dtype=np.float64)
            total_ties = 0
            total_conc = 0.0
            total_pairs = 0
            by_dom_vals: dict[str, list[float]] = collections.defaultdict(list)
            for idx, t in enumerate(eligible):
                tm, ties = _task_credits(t[pair_field], smap)
                vals[idx] = tm
                total_ties += ties
                np_here = len(t[pair_field])
                total_conc += tm * np_here
                total_pairs += np_here
                by_dom_vals[t["domain"]].append(tm)
            task_vecs[v] = vals
            bd = _bootstrap_task_means(weights, vals)
            draw_vecs[v] = bd
            entry = _entry_from_draws(float(vals.mean()), bd, null=0.5)
            entry["pair_equal_auc"] = float(total_conc / total_pairs)
            entry["n_ties"] = int(total_ties)
            entry["tie_rate"] = float(total_ties / total_pairs)
            entry["by_domain_task_equal"] = {
                dom: float(np.mean(vs)) for dom, vs in sorted(by_dom_vals.items())
            }
            views_out[v] = entry

        diffs_out = {}
        for a, b, label in contrasts:
            dv = task_vecs[a] - task_vecs[b]
            dd = draw_vecs[a] - draw_vecs[b]
            entry = _entry_from_draws(float(dv.mean()), dd, null=0.0)
            entry["by_domain_task_equal"] = {
                dom: float(np.mean([dv[i] for i, d in enumerate(task_domains) if d == dom]))
                for dom in sorted(dom_tasks)
            }
            diffs_out[label] = entry

        judge_out[j] = {
            "views": views_out,
            "paired_diffs": diffs_out,
        }

    return {
        "n_tasks": len(eligible),
        "n_tasks_by_domain": {d: int(dom_tasks[d]) for d in sorted(dom_tasks)},
        "n_pairs": len(all_pairs),
        "n_pairs_by_domain": {d: int(dom_pairs[d]) for d in sorted(dom_pairs)},
        "mean_pairs_per_task": float(len(all_pairs) / len(eligible)),
        "pairs_per_task_counts": {str(k): int(mult[k]) for k in sorted(mult)},
        "distinct_c2_sha_per_task": {str(k): int(n_distinct_sha_dist[k]) for k in sorted(n_distinct_sha_dist)},
        "failed_runs_per_task": {str(k): int(fail_count_dist[k]) for k in sorted(fail_count_dist)},
        "directions": direction_summary(all_pairs),
        "judges": judge_out,
    }


def c2_exact_noise_summary(tasks: list[dict], scores: dict, judges: tuple[str, ...] = FRONT) -> dict:
    """Measure non-determinism of judge C2 scores across byte-identical exact-SHA failed-passed pairs."""
    exact_pairs = [p for t in tasks for p in t["exact_pairs"]]
    out = {}
    for j in judges:
        smap = scores[j]["C2"]
        diffs = np.array([abs(smap[fr.key_str] - smap[pr.key_str]) for fr, pr in exact_pairs], dtype=np.float64)
        out[j] = {
            "n_exact_pairs": int(len(diffs)),
            "n_equal_scores": int(np.sum(diffs == 0.0)),
            "equal_score_rate": float(np.mean(diffs == 0.0)),
            "mean_abs_diff": float(np.mean(diffs)),
            "median_abs_diff": float(np.median(diffs)),
            "max_abs_diff": float(np.max(diffs)),
        }
    return out


def hash_diagnostics(board, tasks: list[dict], c2_hashes: dict[str, str],
                     c2_lengths: dict[str, tuple[int, int]] | None = None) -> dict:
    """Diagnostics explaining what C2 SHA-256 captures and how the exact subset is selected."""
    sha_to_tasks: dict[str, set[str]] = collections.defaultdict(set)
    for r in board.runs:
        sha_to_tasks[c2_hashes[r.key_str]].add(r.group_str)
    cross_task_shas = {s: ts for s, ts in sha_to_tasks.items() if len(ts) > 1}
    cross_dom_mix = collections.Counter(
        tuple(sorted({t.split("|")[0] for t in ts})) for ts in cross_task_shas.values()
    )

    within_task_pair_sha = collections.Counter()
    by_model_pair: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"same": 0, "diff": 0})
    by_task_runs: dict[str, list] = collections.defaultdict(list)
    for r in board.runs:
        by_task_runs[r.group_str].append(r)
    for task_id in sorted(by_task_runs):
        runs = sorted(by_task_runs[task_id], key=lambda r: r.key_str)
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                same = c2_hashes[runs[i].key_str] == c2_hashes[runs[j].key_str]
                within_task_pair_sha["same" if same else "diff"] += 1
                m1, m2 = sorted((str(runs[i].agent_model), str(runs[j].agent_model)))
                by_model_pair[f"{m1}|{m2}"]["same" if same else "diff"] += 1

    diag = {
        "n_runs": len(board),
        "n_tasks": len(tasks),
        "n_tasks_by_domain": dict(sorted(collections.Counter(t["domain"] for t in tasks).items())),
        "n_active_at_k4": int(len(board.active(K_EARLY))),
        "min_n_steps": int(board.n_steps().min()),
        "n_distinct_outer_folds_per_task": {
            str(k): int(v) for k, v in sorted(collections.Counter(len(t["outer_folds"]) for t in tasks).items())
        },
        "n_distinct_c2_sha_global": len(sha_to_tasks),
        "n_c2_sha_in_multiple_tasks": len(cross_task_shas),
        "multi_task_sha_domains": {
            "+".join(doms): int(c) for doms, c in sorted(cross_dom_mix.items())
        },
        "distinct_c2_sha_per_task_all_165": {
            str(k): int(v) for k, v in sorted(collections.Counter(t["n_distinct_c2_sha"] for t in tasks).items())
        },
        "within_task_all_run_pairs_same_sha": int(within_task_pair_sha["same"]),
        "within_task_all_run_pairs_diff_sha": int(within_task_pair_sha["diff"]),
        "within_task_model_pair_sha_match": {k: dict(v) for k, v in sorted(by_model_pair.items())},
        "task_outcome_counts": {
            "all_passed": sum(1 for t in tasks if t["n_failed"] == 0),
            "mixed": sum(1 for t in tasks if t["all_pairs"]),
            "all_failed": sum(1 for t in tasks if t["n_passed"] == 0),
            "mixed_with_exact_c2_sha": sum(1 for t in tasks if t["exact_pairs"]),
            "mixed_excluded_no_exact_c2_sha": sum(1 for t in tasks if t["all_pairs"] and not t["exact_pairs"]),
        },
    }

    if c2_lengths is not None:
        sha_lens: dict[str, set[tuple[int, int]]] = collections.defaultdict(set)
        for r in board.runs:
            sha_lens[c2_hashes[r.key_str]].add(c2_lengths[r.key_str])
        same_len_tasks = 0
        for t in tasks:
            if not t["all_pairs"]:
                continue
            if any(c2_lengths[fr.key_str] == c2_lengths[pr.key_str] for fr, pr in t["all_pairs"]):
                same_len_tasks += 1
        diag["length_comparison"] = {
            "c2_shas_with_multiple_token_char_lengths": sum(1 for v in sha_lens.values() if len(v) > 1),
            "mixed_tasks_with_equal_token_char_length": same_len_tasks,
            "mixed_tasks_with_equal_sha": sum(1 for t in tasks if t["exact_pairs"]),
        }
    return diag


def _round_obj(obj, nd: int = 6):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round_obj(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_obj(v, nd) for v in obj]
    return obj


def build_report(hashes_path: Path = HASHES_PATH,
                 lengths_path: Path | None = LENGTHS_PATH,
                 n_boot: int = N_BOOT,
                 seed: int = SEED) -> dict:
    """Compute the full standalone tau-bench C2 exact-request hash-match sensitivity report."""
    boards = load_boards()
    folds = load_folds()
    board = boards[TAUBENCH]
    outer = folds.outer_ids(board)

    c2_hashes = load_c2_hashes(hashes_path)
    c2_lengths = load_c2_lengths(lengths_path) if (lengths_path is not None and Path(lengths_path).exists()) else None
    scores, non_ok_status = load_frontier_scores(board, FRONT)
    tasks = build_task_groups(board, c2_hashes, outer_folds=outer)

    all_mixed = [t for t in tasks if t["all_pairs"]]
    exact_mixed = [t for t in tasks if t["exact_pairs"]]
    excl_mixed = [t for t in tasks if t["all_pairs"] and not t["exact_pairs"]]

    rate = group_rate_reader(board.labels(), outer, board.agent_models())
    agent_rate = dict(zip(board.key_strs(), rate))
    for j in FRONT:
        scores[j]["agent_rate"] = agent_rate
    subsets = {
        "all_task_matched": evaluate_subset(all_mixed, "all_pairs", scores, FRONT, n_boot=n_boot, seed=seed),
        "exact_request_sha": evaluate_subset(exact_mixed, "exact_pairs", scores, FRONT, n_boot=n_boot, seed=seed),
    }
    selection_decomp = {
        "exact_38_tasks_all_pairs": evaluate_subset(
            exact_mixed, "all_pairs", scores, FRONT, n_boot=n_boot, seed=seed
        ),
        "excluded_30_mixed_tasks_all_pairs": evaluate_subset(
            excl_mixed, "all_pairs", scores, FRONT, n_boot=n_boot, seed=seed
        ),
    }

    report = {
        "analysis": "taubench_c2_exact_request_hashmatch",
        "corpus": TAUBENCH,
        "source_hashes": ("paper/data/" + HASHES_PATH.name if hashes_path == HASHES_PATH else str(hashes_path)),
        "judges": list(FRONT),
        "views": list(VIEWS),
        "baseline": "agent_rate (out-of-fold failure rate, fixed across draws)",
        "weighting": "task_equal_ties_half",
        "label_positive": "failed",
        "bootstrap": {
            "method": "stratified_task_cluster_percentile",
            "strata": "domain (airline, retail)",
            "unit": "eligible task (domain|task_id) within subset",
            "n_boot": int(n_boot),
            "seed": int(seed),
            "confidence_level": 0.95,
            "paired_across_views_within_subset": True,
        },
        "meaning": {
            "hash": (
                "SHA-256 of canonical JSON (sort_keys=True, separators=(',', ':'), ensure_ascii=False) "
                "of the rendered OpenAI-format chat messages for view C2 (k=None): R3_SYSTEM plus "
                "R3_USER_PREFIX + (=== SYSTEM PROMPT === and fitted === FIRST REQUEST ===, no execution "
                "record) + R3_USER_SUFFIX."
            ),
            "why_hashes_differ_within_task": (
                "Tau-bench runs execute with a simulated user whose opening message (FIRST REQUEST) can "
                "vary across runs of the same task; matching exact C2 SHA keeps only runs whose rendered "
                "initial prompt to the judge is byte-identical."
            ),
            "what_hashmatch_does_not_control": (
                "Exact C2 SHA does not hold agent identity or capability fixed (gpt-4o-mini remains "
                "heavily skewed toward failed and claude-4.5-sonnet-thinking-on-10k toward passed), "
                "and LLM judge scores remain non-deterministic on identical C2 prompts."
            ),
        },
        "diagnostics": hash_diagnostics(board, tasks, c2_hashes, c2_lengths=c2_lengths),
        "c2_exact_sha_score_noise": c2_exact_noise_summary(tasks, scores, FRONT),
        "non_ok_parse_status": non_ok_status,
        "subsets": subsets,
        "selection_decomposition": selection_decomp,
    }
    return _round_obj(report, 6)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hashes", type=Path, default=HASHES_PATH)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--indent", type=int, default=1)
    args = ap.parse_args(argv)
    report = build_report(hashes_path=args.hashes, n_boot=args.n_boot, seed=args.seed)
    sys.stdout.write(json.dumps(report, indent=args.indent) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
