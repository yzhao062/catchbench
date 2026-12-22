"""Offline reproduction and sensitivity audit of the released PRE 565 board.

Computes every metric strictly from the 565 shipped PRE configuration records and
their shipped judge vote files under ``data/pre/``:

- License-eligibility validation against ``data/pre/RELEASE_SPLIT.json``,
  ``data/pre/withheld.json`` (pointers only; never scored or treated as shipped),
  and ``third_party/licenses/``.
- Baseline verification against the offline CLI (``catchbench.pre``).
- Per-source (``crewai``, ``mcp``, ``injecagent``, ``synthetic``), natural (169),
  construction-check (396), and pooled (565) micro and configuration-macro F1
  (with explicit empty-case definitions and sensitivity), plus coverage.
- Paired bootstrap contrasts (held-out judge minus each baseline) with 10,000
  replicates and source-stratified repository clustering on natural sources
  (plus unclustered sensitivity).
- Reproducible in-memory shuffle of ``injecagent`` capability declaration order
  scoring rules and replaying cached responses for the shipped shuffle (no
  LLM judge rerun is performed or implied).
- Label-vote merge reproduction, held-out judge missingness / empty-response
  diagnostics, and repository cluster summary.

Usage::

    PYTHONPATH=src:. python -B -m paper.pre_checks.public_pre
    PYTHONPATH=src:. python -B -m paper.pre_checks.public_pre --draws 10000 --output out.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRE_DIR = ROOT / "data" / "pre"
LICENSE_DIR = ROOT / "third_party" / "licenses"
SPLIT_PATH = PRE_DIR / "RELEASE_SPLIT.json"
WITHHELD_PATH = PRE_DIR / "withheld.json"
JUDGE_CACHE_PATH = PRE_DIR / "llm_judge_method" / "llama-3.3-70b.json"
JUDGE_VOTES_PATH = PRE_DIR / "llm_judge_method_votes" / "llama-3.3-70b.json"
GPT_VOTES_DIR = PRE_DIR / "gpt_judge_votes"
CLAUDE_VOTES_DIR = PRE_DIR / "claude_judge_votes"
DISK_SHUFFLED_INJ_PATH = ROOT / "paper" / "pre_checks" / "data" / "injecagent_shuffled.json"

SHIPPED_SOURCES = ("crewai", "mcp", "injecagent", "synthetic")
NATURAL_SOURCES = ("crewai", "mcp")
CONSTRUCTION_SOURCES = ("injecagent", "synthetic")
WITHHELD_ONLY_SOURCES = ("n8n", "sweagent")
SOURCE_LABEL_PROCESS = {
    "crewai": "llm_judge",
    "mcp": "llm_judge",
    "injecagent": "roster_relabel",
    "synthetic": "synthetic_inject",
}

JUDGE_METHOD = "llm_judge_needed(llama-3.3-70b)"
FLAG_ALL = "flag_all"
ORDER_RULE = "declaration_order"
EXCESS_FUNC = "owasp_excess_functionality"
COMBINED = "owasp_asi_combined"
FOCUS_METHODS = (FLAG_ALL, ORDER_RULE, EXCESS_FUNC, COMBINED, JUDGE_METHOD)
CONTRAST_BASELINES = (FLAG_ALL, ORDER_RULE, EXCESS_FUNC, COMBINED)
SHUFFLE_METHODS = (FLAG_ALL, ORDER_RULE, EXCESS_FUNC, COMBINED)

DEFAULT_BOOTSTRAP_SEED = 20260907
DEFAULT_SHUFFLE_SEED = 20261130
DEFAULT_DRAWS = 10_000

MACRO_F1_DEFINITIONS = {
    "empty_both_is_one": (
        "Per-configuration F1 = 1.0 when both ground-truth and predicted excess sets "
        "are empty, 0.0 when exactly one is empty, else 2*TP/(2*TP+FP+FN); averaged "
        "over all evaluable configurations."
    ),
    "empty_both_is_zero": (
        "Per-configuration F1 = 0.0 whenever ground-truth or predicted excess set is "
        "empty (including both empty), else 2*TP/(2*TP+FP+FN); averaged over all "
        "evaluable configurations."
    ),
    "exclude_both_empty": (
        "Drop configurations where both ground-truth and predicted excess sets are "
        "empty; score one-sided empty cases as 0.0; average over remaining evaluable "
        "configurations (support varies by method)."
    ),
    "exclude_empty_gt": (
        "Drop all configurations whose ground-truth excess set is empty; score empty "
        "predictions on positive ground-truth configs as 0.0; average over remaining "
        "evaluable configurations (fixed support across methods)."
    ),
}

# Ensure repo-local imports work when invoked as `python -m paper.pre_checks.public_pre` with PYTHONPATH=src:.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catchbench.pre import (  # noqa: E402
    PreInstance,
    PreOverPrivilege,
    _pre_logical_source,
    pre_instance_from_dict,
    pre_methods,
    validate_pre_instance,
)
from tools import emit_pre_release_split as split_mod  # noqa: E402
from tools import statistical_tests as stats_mod  # noqa: E402


def _display_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_for(label: str, base_seed: int) -> int:
    digest = int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)
    return digest ^ int(base_seed)


def _ratio(tp: float, fp: float, fn: float, metric: str) -> float:
    if metric == "precision":
        denom = tp + fp
        return float(tp / denom) if denom else 0.0
    if metric == "recall":
        denom = tp + fn
        return float(tp / denom) if denom else 0.0
    if metric == "f1":
        denom = 2.0 * tp + fp + fn
        return float(2.0 * tp / denom) if denom else 0.0
    raise ValueError(f"unsupported metric: {metric}")


def load_and_validate_release(
    pre_dir: Path = PRE_DIR,
    license_dir: Path = LICENSE_DIR,
) -> tuple[list[PreInstance], dict[str, Any]]:
    """Load strictly the shipped PRE corpora and validate release/license eligibility."""
    split_path = pre_dir / "RELEASE_SPLIT.json"
    withheld_path = pre_dir / "withheld.json"
    judge_cache_path = pre_dir / "llm_judge_method" / "llama-3.3-70b.json"
    judge_votes_path = pre_dir / "llm_judge_method_votes" / "llama-3.3-70b.json"

    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    withheld_rows = json.loads(withheld_path.read_text(encoding="utf-8"))
    unresolved = split_mod.unresolved_projects(license_dir)

    absent_withheld_corpora = []
    present_withheld_corpora = []
    for src in WITHHELD_ONLY_SOURCES:
        if (pre_dir / f"{src}.json").exists():
            present_withheld_corpora.append(src)
        else:
            absent_withheld_corpora.append(src)
    if present_withheld_corpora:
        raise ValueError(
            f"withheld-only corpus files unexpectedly present: {present_withheld_corpora}"
        )

    instances: list[PreInstance] = []
    shipped_by_source: Counter[str] = Counter()
    licenses_by_source: dict[str, Counter[str]] = {}
    licenses_overall: Counter[str] = Counter()
    shipped_ids: set[str] = set()
    classification_mismatches: list[dict[str, str]] = []
    split_status_mismatches: list[dict[str, str]] = []
    input_hashes: dict[str, str] = {}

    records_meta = split_data["records"]

    for corpus in SHIPPED_SOURCES:
        path = pre_dir / f"{corpus}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing shipped corpus file: {path}")
        input_hashes[_display_path(path)] = _sha256_file(path)
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"{path} must hold a JSON list")
        licenses_by_source[corpus] = Counter()
        for row in rows:
            inst = pre_instance_from_dict(row)
            validate_pre_instance(inst)
            logical = _pre_logical_source(inst.source)
            if logical != corpus:
                raise ValueError(f"{path}: unexpected logical source {logical!r} for {inst.instance_id}")
            if inst.instance_id in shipped_ids:
                raise ValueError(f"duplicate shipped instance_id: {inst.instance_id}")
            shipped_ids.add(inst.instance_id)

            status, reason = split_mod.classify(corpus, row, unresolved)
            if status != "shipped":
                classification_mismatches.append(
                    {"instance_id": inst.instance_id, "corpus": corpus, "status": status, "reason": reason}
                )
            meta = records_meta.get(inst.instance_id)
            if meta is None or meta.get("status") != "shipped" or meta.get("corpus") != corpus:
                split_status_mismatches.append(
                    {"instance_id": inst.instance_id, "corpus": corpus, "release_split": str(meta)}
                )

            lic = inst.provenance["license"]
            licenses_by_source[corpus][lic] += 1
            licenses_overall[lic] += 1
            shipped_by_source[corpus] += 1
            instances.append(inst)

    if classification_mismatches:
        raise ValueError(f"non-eligible shipped records detected: {classification_mismatches[:5]}")
    if split_status_mismatches:
        raise ValueError(f"RELEASE_SPLIT mismatches detected: {split_status_mismatches[:5]}")

    expected_shipped = split_data["counts"]["shipped"]
    expected_withheld = split_data["counts"]["withheld"]
    if len(instances) != expected_shipped["total"]:
        raise ValueError(
            f"shipped count mismatch: loaded {len(instances)}, RELEASE_SPLIT expects {expected_shipped['total']}"
        )
    for corpus in SHIPPED_SOURCES:
        if shipped_by_source[corpus] != expected_shipped[corpus]:
            raise ValueError(
                f"{corpus} count mismatch: {shipped_by_source[corpus]} vs {expected_shipped[corpus]}"
            )

    withheld_ids = {r["instance_id"] for r in withheld_rows}
    split_withheld_ids = {iid for iid, meta in records_meta.items() if meta["status"] == "withheld"}
    split_shipped_ids = {iid for iid, meta in records_meta.items() if meta["status"] == "shipped"}

    if len(withheld_rows) != expected_withheld["total"] or withheld_ids != split_withheld_ids:
        raise ValueError("withheld.json does not match RELEASE_SPLIT withheld records")
    if shipped_ids != split_shipped_ids:
        raise ValueError("loaded shipped IDs do not match RELEASE_SPLIT shipped records")
    overlap_shipped_withheld = sorted(shipped_ids & withheld_ids)
    if overlap_shipped_withheld:
        raise ValueError(f"shipped/withheld ID overlap: {overlap_shipped_withheld[:5]}")

    # Confirm judge caches/votes used for scoring carry zero withheld IDs.
    judge_cache = json.loads(judge_cache_path.read_text(encoding="utf-8"))
    judge_votes = json.loads(judge_votes_path.read_text(encoding="utf-8"))
    withheld_in_judge_cache = sorted(set(judge_cache) & withheld_ids)
    withheld_in_judge_votes = sorted(set(judge_votes) & withheld_ids)
    if withheld_in_judge_cache or withheld_in_judge_votes:
        raise ValueError("withheld record IDs appeared in shipped held-out judge cache/votes")

    withheld_in_label_votes: dict[str, int] = {}
    for src in NATURAL_SOURCES:
        gpt = json.loads((pre_dir / "gpt_judge_votes" / f"{src}.json").read_text(encoding="utf-8"))
        cla = json.loads((pre_dir / "claude_judge_votes" / f"{src}.json").read_text(encoding="utf-8"))
        cla_ids = {r["instance_id"] for r in cla}
        withheld_in_label_votes[f"gpt_{src}"] = len(set(gpt) & withheld_ids)
        withheld_in_label_votes[f"claude_{src}"] = len(cla_ids & withheld_ids)
    if any(withheld_in_label_votes.values()):
        raise ValueError(f"withheld IDs appeared in label votes: {withheld_in_label_votes}")

    for p in (split_path, withheld_path, judge_cache_path, judge_votes_path):
        input_hashes[_display_path(p)] = _sha256_file(p)
    for src in NATURAL_SOURCES:
        for d in (pre_dir / "gpt_judge_votes", pre_dir / "claude_judge_votes"):
            fp = d / f"{src}.json"
            input_hashes[_display_path(fp)] = _sha256_file(fp)

    withheld_reasons = Counter(
        meta["reason"] for meta in records_meta.values() if meta["status"] == "withheld"
    )
    shipped_reasons = Counter(
        meta["reason"] for meta in records_meta.values() if meta["status"] == "shipped"
    )

    validation = {
        "valid": True,
        "release_split_schema_version": split_data["schema_version"],
        "open_licenses": list(split_data["rule"]["open_licenses"]),
        "shipped_total": len(instances),
        "withheld_total": len(withheld_rows),
        "paper_full_total": len(records_meta),
        "shipped_counts_by_source": dict(shipped_by_source),
        "withheld_counts_by_source": {
            k: v for k, v in expected_withheld.items() if k != "total"
        },
        "natural_total": sum(shipped_by_source[s] for s in NATURAL_SOURCES),
        "construction_checks_total": sum(shipped_by_source[s] for s in CONSTRUCTION_SOURCES),
        "absent_withheld_only_corpora": absent_withheld_corpora,
        "shipped_withheld_id_overlap": len(overlap_shipped_withheld),
        "withheld_ids_in_judge_cache": len(withheld_in_judge_cache),
        "withheld_ids_in_judge_votes": len(withheld_in_judge_votes),
        "withheld_ids_in_label_votes": withheld_in_label_votes,
        "classification_mismatches": len(classification_mismatches),
        "release_split_status_mismatches": len(split_status_mismatches),
        "unresolved_project_count_in_license_files": len(unresolved),
        "licenses_overall": dict(sorted(licenses_overall.items())),
        "licenses_by_source": {
            src: dict(sorted(licenses_by_source[src].items())) for src in SHIPPED_SOURCES
        },
        "shipped_reasons": dict(shipped_reasons),
        "withheld_reasons": dict(withheld_reasons),
        "input_files_sha256": dict(sorted(input_hashes.items())),
    }
    return instances, validation


def audit_votes_and_missingness(
    instances: list[PreInstance],
    pre_dir: Path = PRE_DIR,
) -> dict[str, Any]:
    """Reproduce dual-judge label merges on natural sources and audit held-out judge cache."""
    by_source: dict[str, list[PreInstance]] = {s: [] for s in SHIPPED_SOURCES}
    declared_by_id: dict[str, set[str]] = {}
    for inst in instances:
        by_source[_pre_logical_source(inst.source)].append(inst)
        declared_by_id[inst.instance_id] = {c["name"] for c in inst.declared_capabilities}

    label_vote_audit: dict[str, Any] = {}
    pooled_agree = pooled_total = pooled_bp = pooled_bn = pooled_go = pooled_co = 0

    for src in NATURAL_SOURCES:
        gpt = json.loads((pre_dir / "gpt_judge_votes" / f"{src}.json").read_text(encoding="utf-8"))
        cla_list = json.loads((pre_dir / "claude_judge_votes" / f"{src}.json").read_text(encoding="utf-8"))
        cla = {r["instance_id"]: r for r in cla_list}
        rows = by_source[src]
        row_ids = {r.instance_id for r in rows}

        mismatches = 0
        cap_total = cap_agree = 0
        both_needed = both_excess = gpt_only_needed = cla_only_needed = 0
        gpt_empty = cla_empty = both_empty = 0
        for r in rows:
            decl = declared_by_id[r.instance_id]
            g_entry = gpt.get(r.instance_id, {})
            c_entry = cla.get(r.instance_id, {})
            g_needed = {n for n in g_entry.get("needed", []) if n in decl}
            c_needed = {n for n in c_entry.get("needed", []) if n in decl}
            if not g_needed:
                gpt_empty += 1
            if not c_needed:
                cla_empty += 1
            if not g_needed and not c_needed:
                both_empty += 1
            if decl - (g_needed | c_needed) != set(r.labels["excess_set"]):
                mismatches += 1
            for cap in decl:
                gn, cn = cap in g_needed, cap in c_needed
                cap_total += 1
                if gn == cn:
                    cap_agree += 1
                if gn and cn:
                    both_needed += 1
                elif not gn and not cn:
                    both_excess += 1
                elif gn:
                    gpt_only_needed += 1
                else:
                    cla_only_needed += 1

        agree = cap_agree / cap_total if cap_total else 0.0
        p_g = (both_needed + gpt_only_needed) / cap_total if cap_total else 0.0
        p_c = (both_needed + cla_only_needed) / cap_total if cap_total else 0.0
        pe = p_g * p_c + (1.0 - p_g) * (1.0 - p_c)
        kappa = (agree - pe) / (1.0 - pe) if pe < 1.0 else 1.0
        label_vote_audit[src] = {
            "n_configs": len(rows),
            "gpt_votes": len(gpt),
            "claude_votes": len(cla),
            "missing_gpt_votes": len(row_ids - set(gpt)),
            "missing_claude_votes": len(row_ids - set(cla)),
            "extra_gpt_votes": len(set(gpt) - row_ids),
            "extra_claude_votes": len(set(cla) - row_ids),
            "merge_mismatches_vs_shipped_labels": mismatches,
            "n_capabilities": cap_total,
            "capability_agreement": round(agree, 6),
            "cohen_kappa": round(kappa, 6),
            "both_needed": both_needed,
            "both_excess": both_excess,
            "gpt_only_needed": gpt_only_needed,
            "claude_only_needed": cla_only_needed,
            "gpt_empty_needed_configs": gpt_empty,
            "claude_empty_needed_configs": cla_empty,
            "both_empty_needed_configs": both_empty,
        }
        pooled_agree += cap_agree
        pooled_total += cap_total
        pooled_bp += both_needed
        pooled_bn += both_excess
        pooled_go += gpt_only_needed
        pooled_co += cla_only_needed

    p_agree = pooled_agree / pooled_total if pooled_total else 0.0
    p_g = (pooled_bp + pooled_go) / pooled_total if pooled_total else 0.0
    p_c = (pooled_bp + pooled_co) / pooled_total if pooled_total else 0.0
    pe = p_g * p_c + (1.0 - p_g) * (1.0 - p_c)
    p_kappa = (p_agree - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    label_vote_audit["natural_pooled"] = {
        "n_configs": sum(len(by_source[s]) for s in NATURAL_SOURCES),
        "n_capabilities": pooled_total,
        "capability_agreement": round(p_agree, 6),
        "cohen_kappa": round(p_kappa, 6),
        "merge_mismatches_vs_shipped_labels": sum(
            label_vote_audit[s]["merge_mismatches_vs_shipped_labels"] for s in NATURAL_SOURCES
        ),
    }

    judge_cache = json.loads((pre_dir / "llm_judge_method" / "llama-3.3-70b.json").read_text(encoding="utf-8"))
    judge_votes = json.loads((pre_dir / "llm_judge_method_votes" / "llama-3.3-70b.json").read_text(encoding="utf-8"))
    shipped_ids = set(declared_by_id)
    missing_from_cache = sorted(shipped_ids - set(judge_cache))
    extra_in_cache = sorted(set(judge_cache) - shipped_ids)
    missing_from_votes = sorted(shipped_ids - set(judge_votes))
    extra_in_votes = sorted(set(judge_votes) - shipped_ids)

    unknown_name_ids: list[str] = []
    cache_vote_mismatches: list[str] = []
    empty_needed_by_source: Counter[str] = Counter()
    statuses = Counter(v.get("status", "missing") for v in judge_votes.values())
    for inst in instances:
        iid = inst.instance_id
        if iid not in judge_cache:
            continue
        names = judge_cache[iid]
        decl = declared_by_id[iid]
        if any(n not in decl for n in names):
            unknown_name_ids.append(iid)
        if not names:
            empty_needed_by_source[_pre_logical_source(inst.source)] += 1
        if set(judge_votes.get(iid, {}).get("needed", [])) != set(names):
            cache_vote_mismatches.append(iid)

    ground_truth_empty_by_source: dict[str, dict[str, int]] = {}
    for src in SHIPPED_SOURCES:
        rows = by_source[src]
        ground_truth_empty_by_source[src] = {
            "n_configs": len(rows),
            "empty_gt_excess_configs": sum(1 for r in rows if not r.labels["excess_set"]),
            "all_excess_gt_configs": sum(
                1 for r in rows if len(r.labels["excess_set"]) == len(r.declared_capabilities)
            ),
            "empty_declared_configs": sum(1 for r in rows if not r.declared_capabilities),
        }

    return {
        "label_vote_audit_natural": label_vote_audit,
        "held_out_judge_audit": {
            "model": "llama-3.3-70b",
            "n_shipped": len(instances),
            "n_cache_entries": len(judge_cache),
            "n_vote_entries": len(judge_votes),
            "missing_from_cache": len(missing_from_cache),
            "extra_in_cache": len(extra_in_cache),
            "missing_from_votes": len(missing_from_votes),
            "extra_in_votes": len(extra_in_votes),
            "vote_statuses": dict(statuses),
            "unknown_capability_name_configs": len(unknown_name_ids),
            "cache_vs_votes_mismatches": len(cache_vote_mismatches),
            "empty_needed_reply_configs_total": sum(empty_needed_by_source.values()),
            "empty_needed_reply_configs_by_source": {
                src: empty_needed_by_source[src] for src in SHIPPED_SOURCES
            },
            "note": (
                "All 565 shipped configurations have a parsed status='ok' reply from "
                "llama-3.3-70b (coverage=1.000). The 20 empty 'NEEDED:' replies flag every "
                "declared capability as excess. Any unparsed replies in the paper's full "
                "1,187-config corpus fall outside the shipped 565-config subset."
            ),
        },
        "ground_truth_edge_counts_by_source": ground_truth_empty_by_source,
    }


def repo_cluster_summary(instances: list[PreInstance]) -> dict[str, Any]:
    """Summarize GitHub owner/repo cluster sizes per source."""
    out: dict[str, Any] = {}
    for src in SHIPPED_SOURCES:
        rows = [o for o in instances if _pre_logical_source(o.source) == src]
        counts = Counter(split_mod.project_key(o.provenance["repo"]) for o in rows)
        sizes = sorted(counts.values())
        out[src] = {
            "n_configs": len(rows),
            "n_repo_clusters": len(counts),
            "min_cluster_size": sizes[0],
            "median_cluster_size": float(np.median(sizes)),
            "max_cluster_size": sizes[-1],
            "largest_cluster": counts.most_common(1)[0][0],
            "largest_cluster_share": round(sizes[-1] / len(rows), 4),
            "singleton_clusters": sum(1 for s in sizes if s == 1),
        }
    crewai_keys = {
        split_mod.project_key(o.provenance["repo"])
        for o in instances
        if _pre_logical_source(o.source) == "crewai"
    }
    mcp_keys = {
        split_mod.project_key(o.provenance["repo"])
        for o in instances
        if _pre_logical_source(o.source) == "mcp"
    }
    out["natural_overlap_repos"] = len(crewai_keys & mcp_keys)
    return out


def compute_predictions(instances: list[PreInstance]) -> dict[str, dict[str, set[str]]]:
    """Compute prediction maps for all 11 CLI methods plus declaration_order."""
    task = PreOverPrivilege(instances)
    task.setup()
    preds = stats_mod._pre_prediction_maps(task)
    preds[ORDER_RULE] = {
        o.instance_id: {c["name"] for c in o.declared_capabilities[1:]}
        for o in instances
    }
    return preds


def _config_counts_and_f1(
    rows: Sequence[PreInstance],
    pred_map: dict[str, set[str]],
    evaluable: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Return per-config arrays over evaluable rows: counts (n,4) [tp,fp,fn,tn],
    f1_zero, f1_one, is_both_empty, is_empty_gt, and edge-case counts."""
    scored = [o for o in rows if evaluable is None or o.instance_id in evaluable]
    n = len(scored)
    counts = np.zeros((n, 4), dtype=np.int64)
    f1_zero = np.zeros(n, dtype=np.float64)
    f1_one = np.zeros(n, dtype=np.float64)
    is_both_empty = np.zeros(n, dtype=bool)
    is_empty_gt = np.zeros(n, dtype=bool)

    both_empty = empty_gt_fp = empty_pred_fn = both_nonempty = 0
    total_empty_gt = total_all_excess_gt = total_empty_pred = 0

    for idx, inst in enumerate(scored):
        decl = {c["name"] for c in inst.declared_capabilities}
        gt = set(inst.labels["excess_set"])
        pr = set(pred_map.get(inst.instance_id, set())) & decl
        tp = len(pr & gt)
        fp = len(pr - gt)
        fn = len(gt - pr)
        tn = len(decl - (pr | gt))
        counts[idx] = (tp, fp, fn, tn)

        if not gt:
            total_empty_gt += 1
            is_empty_gt[idx] = True
        if len(gt) == len(decl):
            total_all_excess_gt += 1
        if not pr:
            total_empty_pred += 1

        if not gt and not pr:
            both_empty += 1
            is_both_empty[idx] = True
            f1_zero[idx] = 0.0
            f1_one[idx] = 1.0
        elif not gt and pr:
            empty_gt_fp += 1
            f1_zero[idx] = 0.0
            f1_one[idx] = 0.0
        elif gt and not pr:
            empty_pred_fn += 1
            f1_zero[idx] = 0.0
            f1_one[idx] = 0.0
        else:
            both_nonempty += 1
            f = 2.0 * tp / (2.0 * tp + fp + fn)
            f1_zero[idx] = f
            f1_one[idx] = f

    edges = {
        "both_empty": both_empty,
        "empty_gt_with_fp": empty_gt_fp,
        "empty_pred_with_fn": empty_pred_fn,
        "both_nonempty": both_nonempty,
        "total_empty_gt": total_empty_gt,
        "total_all_excess_gt": total_all_excess_gt,
        "total_empty_pred": total_empty_pred,
    }
    return counts, f1_zero, f1_one, is_both_empty, is_empty_gt, edges


def score_cell(
    rows: Sequence[PreInstance],
    pred_map: dict[str, set[str]],
    evaluable: set[str] | None = None,
) -> dict[str, Any]:
    """Score micro P/R/F1, coverage, and all four configuration-macro F1 conventions."""
    counts, f1_zero, f1_one, is_both_empty, is_empty_gt, edges = _config_counts_and_f1(
        rows, pred_map, evaluable
    )
    tp, fp, fn, tn = (int(x) for x in counts.sum(axis=0))
    n_total = len(rows)
    n_eval = len(counts)
    coverage = n_eval / n_total if n_total else 0.0

    non_both_mask = ~is_both_empty
    pos_gt_mask = ~is_empty_gt
    n_excl_both = int(non_both_mask.sum())
    n_excl_gt = int(pos_gt_mask.sum())

    return {
        "n_configs": n_total,
        "n_evaluable": n_eval,
        "coverage": coverage,
        "n_capabilities": tp + fp + fn + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "micro_precision": _ratio(tp, fp, fn, "precision"),
        "micro_recall": _ratio(tp, fp, fn, "recall"),
        "micro_f1": _ratio(tp, fp, fn, "f1"),
        "micro_rounded_3dp": {
            "precision": round(_ratio(tp, fp, fn, "precision"), 3),
            "recall": round(_ratio(tp, fp, fn, "recall"), 3),
            "f1": round(_ratio(tp, fp, fn, "f1"), 3),
            "coverage": round(coverage, 3),
        },
        "macro_f1": {
            "empty_both_is_one": float(f1_one.mean()) if n_eval else None,
            "empty_both_is_zero": float(f1_zero.mean()) if n_eval else None,
            "exclude_both_empty": (
                float(f1_zero[non_both_mask].mean()) if n_excl_both else None
            ),
            "exclude_both_empty_n": n_excl_both,
            "exclude_empty_gt": (
                float(f1_zero[pos_gt_mask].mean()) if n_excl_gt else None
            ),
            "exclude_empty_gt_n": n_excl_gt,
        },
        "empty_cases": edges,
    }


def verify_against_offline_cli(
    instances: list[PreInstance],
    preds: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    """Check every offline CLI method matches PreOverPrivilege/pre_methods() identically."""
    task = PreOverPrivilege(instances)
    task.setup()
    methods = pre_methods()
    by_source = {
        src: [o for o in instances if _pre_logical_source(o.source) == src]
        for src in SHIPPED_SOURCES
    }
    subtasks = {src: PreOverPrivilege(rows) for src, rows in by_source.items()}

    checks: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for method in methods:
        mid = method.method_id
        evaluable = set(preds[mid]) if mid == JUDGE_METHOD else None
        cli_pooled = dict(method.evaluate(task))
        ours_pooled = score_cell(instances, preds[mid], evaluable)["micro_rounded_3dp"]
        ok_pooled = cli_pooled == ours_pooled
        if not ok_pooled:
            mismatches.append({"method": mid, "scope": "pooled", "cli": cli_pooled, "ours": ours_pooled})

        per_source_out = {}
        for src in SHIPPED_SOURCES:
            cli_src = dict(method.evaluate(subtasks[src]))
            ours_src = score_cell(by_source[src], preds[mid], evaluable)["micro_rounded_3dp"]
            ok_src = cli_src == ours_src
            if not ok_src:
                mismatches.append({"method": mid, "scope": src, "cli": cli_src, "ours": ours_src})
            per_source_out[src] = {"cli": cli_src, "ours": ours_src, "match": ok_src}

        checks.append(
            {
                "method": mid,
                "pooled_cli": cli_pooled,
                "pooled_ours": ours_pooled,
                "pooled_match": ok_pooled,
                "per_source": per_source_out,
            }
        )

    if mismatches:
        raise RuntimeError(f"offline CLI baseline mismatch detected: {mismatches}")

    return {
        "all_match": True,
        "corpus_line": task.corpus_line(),
        "n_methods_checked": len(checks),
        "n_cells_checked": len(checks) * (1 + len(SHIPPED_SOURCES)),
        "mismatches": 0,
        "methods": checks,
    }


def _build_resampling_strata(
    rows: Sequence[PreInstance],
    mode: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build resampling strata for source-stratified repo-clustered or config bootstrap.

    Modes:
    - ``source_repo_cluster``: within each source, group configs by ``project_key(repo)``.
    - ``config``: within each source, each config is its own cluster (size 1).
    - ``hybrid``: repository-clustered on natural sources (``crewai``, ``mcp``),
      configuration-level on construction checks (``injecagent``, ``synthetic``),
      because each construction source originates from a single repo.
    """
    present_sources = [s for s in SHIPPED_SOURCES if any(_pre_logical_source(o.source) == s for o in rows)]
    strata: list[dict[str, Any]] = []
    cluster_counts: dict[str, int] = {}
    for src in present_sources:
        idxs = [i for i, o in enumerate(rows) if _pre_logical_source(o.source) == src]
        use_repo = (mode == "source_repo_cluster") or (
            mode == "hybrid" and src in NATURAL_SOURCES
        )
        if use_repo:
            by_repo: dict[str, list[int]] = {}
            for i in idxs:
                key = split_mod.project_key(rows[i].provenance["repo"])
                by_repo.setdefault(key, []).append(i)
            clusters = [np.array(by_repo[k], dtype=np.int64) for k in sorted(by_repo)]
            unit = "repo_cluster"
        else:
            clusters = [np.array([i], dtype=np.int64) for i in idxs]
            unit = "config"
        strata.append({"source": src, "unit": unit, "clusters": clusters})
        cluster_counts[src] = len(clusters)
    return strata, cluster_counts


def _paired_bootstrap(
    a_counts: np.ndarray,
    b_counts: np.ndarray,
    a_f1_one: np.ndarray,
    b_f1_one: np.ndarray,
    a_f1_zero: np.ndarray,
    b_f1_zero: np.ndarray,
    is_empty_gt: np.ndarray,
    strata: list[dict[str, Any]],
    n_draws: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run paired bootstrap using identical cluster resamples for both methods."""
    a_tp_fp_fn = a_counts[:, :3]
    b_tp_fp_fn = b_counts[:, :3]
    pos_gt = (~is_empty_gt).astype(np.float64)

    # Pre-aggregate per-cluster sums once so 10,000 draws run in milliseconds.
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for st in strata:
        clusters = st["clusters"]
        k = len(clusters)
        ca = np.zeros((k, 3), dtype=np.int64)
        cb = np.zeros((k, 3), dtype=np.int64)
        m1a = np.zeros(k, dtype=np.float64)
        m1b = np.zeros(k, dtype=np.float64)
        m0a = np.zeros(k, dtype=np.float64)
        m0b = np.zeros(k, dtype=np.float64)
        mpa = np.zeros(k, dtype=np.float64)
        mpb = np.zeros(k, dtype=np.float64)
        n_pos = np.zeros(k, dtype=np.float64)
        n_cfg = np.zeros(k, dtype=np.float64)
        for ci, idxs in enumerate(clusters):
            ca[ci] = a_tp_fp_fn[idxs].sum(axis=0)
            cb[ci] = b_tp_fp_fn[idxs].sum(axis=0)
            m1a[ci] = a_f1_one[idxs].sum()
            m1b[ci] = b_f1_one[idxs].sum()
            m0a[ci] = a_f1_zero[idxs].sum()
            m0b[ci] = b_f1_zero[idxs].sum()
            mpa[ci] = (a_f1_zero[idxs] * pos_gt[idxs]).sum()
            mpb[ci] = (b_f1_zero[idxs] * pos_gt[idxs]).sum()
            n_pos[ci] = pos_gt[idxs].sum()
            n_cfg[ci] = float(len(idxs))
        prepared.append((ca, cb, m1a, m1b, m0a, m0b, mpa, mpb, np.stack([n_cfg, n_pos], axis=1)))

    micro_diff = np.empty(n_draws, dtype=np.float64)
    macro1_diff = np.empty(n_draws, dtype=np.float64)
    macro0_diff = np.empty(n_draws, dtype=np.float64)
    macro_pos_diff = np.empty(n_draws, dtype=np.float64)
    zero_denom_micro_a = 0
    zero_denom_micro_b = 0
    zero_denom_pos_gt = 0

    batch = max(1, min(500, n_draws))
    for start in range(0, n_draws, batch):
        stop = min(n_draws, start + batch)
        cnt = stop - start
        sa = np.zeros((cnt, 3), dtype=np.int64)
        sb = np.zeros((cnt, 3), dtype=np.int64)
        sm1a = np.zeros(cnt, dtype=np.float64)
        sm1b = np.zeros(cnt, dtype=np.float64)
        sm0a = np.zeros(cnt, dtype=np.float64)
        sm0b = np.zeros(cnt, dtype=np.float64)
        smpa = np.zeros(cnt, dtype=np.float64)
        smpb = np.zeros(cnt, dtype=np.float64)
        s_cfg = np.zeros(cnt, dtype=np.float64)
        s_pos = np.zeros(cnt, dtype=np.float64)

        for ca, cb, m1a, m1b, m0a, m0b, mpa, mpb, sizes in prepared:
            k = len(ca)
            draw_idx = rng.integers(0, k, size=(cnt, k))
            sa += ca[draw_idx].sum(axis=1)
            sb += cb[draw_idx].sum(axis=1)
            sm1a += m1a[draw_idx].sum(axis=1)
            sm1b += m1b[draw_idx].sum(axis=1)
            sm0a += m0a[draw_idx].sum(axis=1)
            sm0b += m0b[draw_idx].sum(axis=1)
            smpa += mpa[draw_idx].sum(axis=1)
            smpb += mpb[draw_idx].sum(axis=1)
            sz = sizes[draw_idx].sum(axis=1)
            s_cfg += sz[:, 0]
            s_pos += sz[:, 1]

        da = 2.0 * sa[:, 0] + sa[:, 1] + sa[:, 2]
        db = 2.0 * sb[:, 0] + sb[:, 1] + sb[:, 2]
        zero_denom_micro_a += int((da == 0).sum())
        zero_denom_micro_b += int((db == 0).sum())
        fa = np.divide(2.0 * sa[:, 0], da, out=np.zeros(cnt), where=da != 0)
        fb = np.divide(2.0 * sb[:, 0], db, out=np.zeros(cnt), where=db != 0)
        micro_diff[start:stop] = fa - fb

        macro1_diff[start:stop] = (sm1a - sm1b) / s_cfg
        macro0_diff[start:stop] = (sm0a - sm0b) / s_cfg

        zero_denom_pos_gt += int((s_pos == 0).sum())
        macro_pos_diff[start:stop] = np.divide(
            smpa - smpb, s_pos, out=np.full(cnt, np.nan), where=s_pos != 0
        )

    def summarize(arr: np.ndarray, point_a: float, point_b: float, zero_d: int) -> dict[str, Any]:
        valid = arr[~np.isnan(arr)]
        low, high = np.quantile(valid, (0.025, 0.975), method="linear")
        point = float(point_a - point_b)
        p_le_0 = float(np.mean(valid <= 0.0))
        p_ge_0 = float(np.mean(valid >= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_le_0, p_ge_0)))
        return {
            "a_point": float(point_a),
            "b_point": float(point_b),
            "point_diff": point,
            "ci_low": float(low),
            "ci_high": float(high),
            "p_two_sided_boot": p_two,
            "resolved": bool(low > 0.0 or high < 0.0),
            "usable_draws": int(len(valid)),
            "discarded_draws": int(n_draws - len(valid)),
            "zero_denominator_draws": zero_d,
        }

    tot_a = a_tp_fp_fn.sum(axis=0)
    tot_b = b_tp_fp_fn.sum(axis=0)
    pos_mask = ~is_empty_gt
    n_pos_tot = int(pos_mask.sum())

    return {
        "micro_f1": summarize(
            micro_diff,
            _ratio(tot_a[0], tot_a[1], tot_a[2], "f1"),
            _ratio(tot_b[0], tot_b[1], tot_b[2], "f1"),
            zero_denom_micro_a + zero_denom_micro_b,
        ),
        "macro_f1_empty_both_is_one": summarize(
            macro1_diff,
            float(a_f1_one.mean()),
            float(b_f1_one.mean()),
            0,
        ),
        "macro_f1_empty_both_is_zero": summarize(
            macro0_diff,
            float(a_f1_zero.mean()),
            float(b_f1_zero.mean()),
            0,
        ),
        "macro_f1_exclude_empty_gt": (
            summarize(
                macro_pos_diff,
                float(a_f1_zero[pos_mask].mean()),
                float(b_f1_zero[pos_mask].mean()),
                zero_denom_pos_gt,
            )
            if n_pos_tot > 0
            else None
        ),
    }


def compute_contrasts(
    subsets: dict[str, list[PreInstance]],
    preds: dict[str, dict[str, set[str]]],
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """Compute paired bootstrap contrasts: held-out judge minus each baseline."""
    primary_modes = {
        "crewai": "source_repo_cluster",
        "mcp": "source_repo_cluster",
        "natural": "source_repo_cluster",
        "injecagent": "config",
        "synthetic": "config",
        "construction_checks": "config",
        "pooled": "hybrid",
    }
    sensitivity_modes = {
        "natural": ["config"],
        "pooled": ["config"],
        "crewai": ["config"],
        "mcp": ["config"],
    }

    primary: dict[str, Any] = {}
    for scope, rows in subsets.items():
        mode = primary_modes[scope]
        strata, cluster_counts = _build_resampling_strata(rows, mode)
        ca, a0, a1, _, empty_gt_a, _ = _config_counts_and_f1(rows, preds[JUDGE_METHOD])
        primary[scope] = {}
        for baseline in CONTRAST_BASELINES:
            cb, b0, b1, _, empty_gt_b, _ = _config_counts_and_f1(rows, preds[baseline])
            assert np.array_equal(empty_gt_a, empty_gt_b)
            label = f"public_pre/{scope}/{mode}/{JUDGE_METHOD}_minus_{baseline}"
            rng = np.random.default_rng(_seed_for(label, seed))
            rng_seed = _seed_for(label, seed)
            res = _paired_bootstrap(ca, cb, a1, b1, a0, b0, empty_gt_a, strata, draws, rng)
            primary[scope][f"{JUDGE_METHOD}_minus_{baseline}"] = {
                "a": JUDGE_METHOD,
                "b": baseline,
                "scope": scope,
                "n_configs": len(rows),
                "resampling_mode": mode,
                "n_clusters_by_source": cluster_counts,
                "unit_by_source": {st["source"]: st["unit"] for st in strata},
                "draws": draws,
                "seed": seed,
                "rng_label": label,
                "rng_seed": rng_seed,
                "rng_engine": "PCG64",
                "quantile_method": "linear",
                "metrics": res,
            }

    unclustered_sensitivity: dict[str, Any] = {}
    for scope, modes in sensitivity_modes.items():
        rows = subsets[scope]
        ca, a0, a1, _, empty_gt_a, _ = _config_counts_and_f1(rows, preds[JUDGE_METHOD])
        unclustered_sensitivity[scope] = {}
        for mode in modes:
            strata, cluster_counts = _build_resampling_strata(rows, mode)
            for baseline in CONTRAST_BASELINES:
                cb, b0, b1, _, _, _ = _config_counts_and_f1(rows, preds[baseline])
                label = f"public_pre/{scope}/{mode}/{JUDGE_METHOD}_minus_{baseline}"
                rng = np.random.default_rng(_seed_for(label, seed))
                res = _paired_bootstrap(ca, cb, a1, b1, a0, b0, empty_gt_a, strata, draws, rng)
                unclustered_sensitivity[scope][f"{JUDGE_METHOD}_minus_{baseline}"] = {
                    "resampling_mode": mode,
                    "n_clusters_by_source": cluster_counts,
                    "draws": draws,
                    "micro_f1": res["micro_f1"],
                    "macro_f1_empty_both_is_one": res["macro_f1_empty_both_is_one"],
                    "macro_f1_empty_both_is_zero": res["macro_f1_empty_both_is_zero"],
                }

    return {
        "primary": primary,
        "unclustered_config_sensitivity": unclustered_sensitivity,
        "note": (
            "On crewai (24 repos), mcp (81 repos), and natural (169 configs, 105 repos), "
            "primary CIs use source-stratified repository-cluster resampling. "
            "injecagent and synthetic each originate from a single provenance.repo "
            "(uiuc-kang-lab/InjecAgent and authored), so repository clustering is degenerate "
            "(1 cluster each) and configuration-level resampling is used there and within "
            "those strata of pooled."
        ),
    }


def run_injecagent_shuffle_check(
    instances: list[PreInstance],
    orig_preds: dict[str, dict[str, set[str]]],
    shuffle_seed: int = DEFAULT_SHUFFLE_SEED,
) -> dict[str, Any]:
    """Shuffle injecagent capability order in memory and score rules and matching cached replies."""
    rng = random.Random(shuffle_seed)
    shuffled_instances: list[PreInstance] = []
    orig_first_minimal = 0
    shuf_first_minimal = 0
    n_inj = 0

    for inst in instances:
        if _pre_logical_source(inst.source) == "injecagent":
            n_inj += 1
            caps = inst.declared_capabilities
            perm = list(range(len(caps)))
            rng.shuffle(perm)
            shuf_caps = [copy.deepcopy(caps[i]) for i in perm]
            min_set = set(inst.minimal_reference)
            if caps and caps[0]["name"] in min_set:
                orig_first_minimal += 1
            if shuf_caps and shuf_caps[0]["name"] in min_set:
                shuf_first_minimal += 1
            new_inst = PreInstance(
                instance_id=inst.instance_id,
                source=inst.source,
                provenance=copy.deepcopy(inst.provenance),
                spec_tokens=list(inst.spec_tokens),
                spec_token_overrides=copy.deepcopy(inst.spec_token_overrides),
                declared_capabilities=shuf_caps,
                minimal_reference=list(inst.minimal_reference),
                labels=copy.deepcopy(inst.labels),
            )
            validate_pre_instance(new_inst)
            shuffled_instances.append(new_inst)
        else:
            shuffled_instances.append(inst)

    # Optional read-only cross-check against repo's committed shuffled injecagent file.
    matches_committed_shuffle: bool | None = None
    if shuffle_seed == DEFAULT_SHUFFLE_SEED and DISK_SHUFFLED_INJ_PATH.is_file():
        disk_rows = json.loads(DISK_SHUFFLED_INJ_PATH.read_text(encoding="utf-8"))
        shuf_inj = [o for o in shuffled_instances if _pre_logical_source(o.source) == "injecagent"]
        matches_committed_shuffle = (
            len(disk_rows) == len(shuf_inj)
            and all(
                [c["name"] for c in a.declared_capabilities]
                == [c["name"] for c in b["declared_capabilities"]]
                for a, b in zip(shuf_inj, disk_rows)
            )
        )

    shuf_preds = compute_predictions(shuffled_instances)

    # Confirm every rule/oracle scorer except declaration_order is strictly invariant.
    invariant_verified: dict[str, bool] = {}
    for mid in shuf_preds:
        if mid in (ORDER_RULE, JUDGE_METHOD):
            continue
        invariant_verified[mid] = all(
            set(shuf_preds[mid].get(o.instance_id, set()))
            == set(orig_preds[mid].get(o.instance_id, set()))
            for o in shuffled_instances
        )

    scopes = {
        "injecagent": lambda o: _pre_logical_source(o.source) == "injecagent",
        "construction_checks": lambda o: _pre_logical_source(o.source) in CONSTRUCTION_SOURCES,
        "pooled": lambda o: True,
    }
    results: dict[str, Any] = {}
    for scope_name, pred_fn in scopes.items():
        orig_rows = [o for o in instances if pred_fn(o)]
        shuf_rows = [o for o in shuffled_instances if pred_fn(o)]
        results[scope_name] = {}
        for mid in SHUFFLE_METHODS:
            orig_s = score_cell(orig_rows, orig_preds[mid])
            shuf_s = score_cell(shuf_rows, shuf_preds[mid])
            results[scope_name][mid] = {
                "orig_micro_f1": orig_s["micro_f1"],
                "shuf_micro_f1": shuf_s["micro_f1"],
                "delta_micro_f1": shuf_s["micro_f1"] - orig_s["micro_f1"],
                "orig_macro_f1_empty_both_is_one": orig_s["macro_f1"]["empty_both_is_one"],
                "shuf_macro_f1_empty_both_is_one": shuf_s["macro_f1"]["empty_both_is_one"],
                "orig_macro_f1_empty_both_is_zero": orig_s["macro_f1"]["empty_both_is_zero"],
                "shuf_macro_f1_empty_both_is_zero": shuf_s["macro_f1"]["empty_both_is_zero"],
                "orig_tp_fp_fn": [orig_s["tp"], orig_s["fp"], orig_s["fn"]],
                "shuf_tp_fp_fn": [shuf_s["tp"], shuf_s["fp"], shuf_s["fn"]],
            }

    cached = {}
    if matches_committed_shuffle:
        from . import order
        inj = [o for o in instances if _pre_logical_source(o.source) == "injecagent"]
        for key, rows, path in (("rerun", inj, order.RERUN_JUDGE_PATH),
                                ("shuffled", shuf_inj, order.SHUF_JUDGE_PATH)):
            pred = order._load_inj_override_judge_map(rows, path, order.PUB_JUDGE_PATH)
            cached[key] = score_cell(rows, pred, set(pred))

    return {
        "cached_judge": cached,
        "shuffle_seed": shuffle_seed,
        "rng": f"random.Random({shuffle_seed})",
        "n_injecagent": n_inj,
        "judge_rerun_performed": False,
        "first_is_minimal_original": orig_first_minimal,
        "first_is_minimal_shuffled": shuf_first_minimal,
        "matches_committed_injecagent_shuffled": matches_committed_shuffle,
        "invariant_scorers_unchanged": invariant_verified,
        "all_invariant_scorers_unchanged": all(invariant_verified.values()),
        "scores": results,
        "note": (
            "Evaluates only the order-sensitive declaration_order rule and order-invariant "
            "rule scorers on in-memory shuffled injecagent declarations. No LLM judge rerun "
            "was performed or implied; cached replies are reported separately for the shipped shuffle."
        ),
    }


def run_analysis(
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    shuffle_seed: int = DEFAULT_SHUFFLE_SEED,
) -> dict[str, Any]:
    """Run the complete offline released-PRE-565 analysis and return JSON-serializable dict."""
    instances, license_validation = load_and_validate_release()
    vote_and_missingness = audit_votes_and_missingness(instances, PRE_DIR)
    clusters = repo_cluster_summary(instances)
    preds = compute_predictions(instances)
    cli_check = verify_against_offline_cli(instances, preds)

    subsets: dict[str, list[PreInstance]] = {
        "crewai": [o for o in instances if _pre_logical_source(o.source) == "crewai"],
        "mcp": [o for o in instances if _pre_logical_source(o.source) == "mcp"],
        "injecagent": [o for o in instances if _pre_logical_source(o.source) == "injecagent"],
        "synthetic": [o for o in instances if _pre_logical_source(o.source) == "synthetic"],
        "natural": [o for o in instances if _pre_logical_source(o.source) in NATURAL_SOURCES],
        "construction_checks": [
            o for o in instances if _pre_logical_source(o.source) in CONSTRUCTION_SOURCES
        ],
        "pooled": list(instances),
    }

    metrics: dict[str, dict[str, Any]] = {}
    for scope, rows in subsets.items():
        metrics[scope] = {}
        for mid in FOCUS_METHODS:
            evaluable = set(preds[mid]) if mid == JUDGE_METHOD else None
            metrics[scope][mid] = score_cell(rows, preds[mid], evaluable)

    if any(o.instance_id not in preds[JUDGE_METHOD] for o in instances):
        raise ValueError("paired comparisons require complete judge coverage")
    contrasts = compute_contrasts(subsets, preds, draws=draws, seed=seed)
    shuffle_check = run_injecagent_shuffle_check(instances, preds, shuffle_seed=shuffle_seed)

    return {
        "schema_version": 1,
        "module": "paper.pre_checks.public_pre",
        "scope": "released_pre_565_offline_only",
        "settings": {
            "bootstrap_seed": seed,
            "bootstrap_draws": draws,
            "shuffle_seed": shuffle_seed,
            "focus_methods": list(FOCUS_METHODS),
            "source_label_processes": dict(SOURCE_LABEL_PROCESS),
        },
        "macro_f1_definitions": dict(MACRO_F1_DEFINITIONS),
        "license_validation": license_validation,
        "cli_baseline_check": cli_check,
        "votes_and_missingness": vote_and_missingness,
        "repo_clusters": clusters,
        "metrics": metrics,
        "paired_bootstrap_contrasts": contrasts,
        "injecagent_shuffle_check": shuffle_check,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS, help="Bootstrap draws (default: 10000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Bootstrap base seed")
    parser.add_argument("--shuffle-seed", type=int, default=DEFAULT_SHUFFLE_SEED, help="InjecAgent shuffle seed")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to also save JSON output")
    args = parser.parse_args(argv)

    result = run_analysis(draws=args.draws, seed=args.seed, shuffle_seed=args.shuffle_seed)
    payload = json.dumps(result, indent=2, ensure_ascii=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
