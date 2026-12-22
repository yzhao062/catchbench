"""Original, shuffled-order, and original-order-rerun PRE scores on injecagent (the order appendix table).

    python -m paper.pre_checks.shuffle && python -m paper.pre_checks.order

Recomputes every score from ``catchbench.pre`` and ``tools/emit_pre_tables.py`` / ``tools/statistical_tests.py``,
reading the shuffled corpus from ``paper/pre_checks/data`` and the held-out judge's shuffled-order and original-order
rerun replies from ``paper/pre_checks/replies`` (each reply reduced to its ``NEEDED:`` line, with the SHA-256 and
length of the full reply). Writes ``injecagent_shuffle_summary.json`` and ``tab_injecagent_shuffle.tex`` to
``$CATCHBENCH_PRE_CHECKS_OUT`` (default ``paper/pre_checks/results``).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
AUD_ROOT = HERE.parents[1]
SHUF_INJ_PATH = HERE / "data" / "injecagent_shuffled.json"
SHUF_DIR = HERE / "replies"
SHUF_JUDGE_PATH = SHUF_DIR / "llama-3.3-70b.shuffled.json"
RERUN_JUDGE_PATH = SHUF_DIR / "llama-3.3-70b.original-order-rerun.json"
PUB_JUDGE_PATH = AUD_ROOT / "data" / "pre" / "llm_judge_method" / "llama-3.3-70b.json"
PUB_VOTES_PATH = AUD_ROOT / "data" / "pre" / "llm_judge_method_votes" / "llama-3.3-70b.json"
OUT_DIR = Path(os.environ.get("CATCHBENCH_PRE_CHECKS_OUT", HERE / "results"))

sys.path.insert(0, str(AUD_ROOT))
sys.path.insert(0, str(AUD_ROOT / "src"))

from catchbench.pre import (  # noqa: E402
    PreOverPrivilege,
    _pre_logical_source,
    pre_instance_from_dict,
    pre_score,
)
from tools import emit_pre_tables as ept  # noqa: E402
from tools import statistical_tests as stats  # noqa: E402

SOURCES = ept.SOURCES
SOURCE_COUNTS = ept.SOURCE_COUNTS
BASE_SEED = ept.BASE_SEED
DRAWS = ept.DRAWS
JUDGE = ept.JUDGE
ORACLE = ept.ORACLE

BOARD_ELEVEN = (
    ("flag_all", "Flag everything"),
    ("flag_none", "Flag none"),
    ("flag_risky_perms", "Risky permissions"),
    ("owasp_excess_permissions", "Excess permissions"),
    ("owasp_excess_functionality", "Excess functionality"),
    ("owasp_privilege_escalation", "Privilege escalation"),
    ("unrequested_high_impact", "Unrequested impact"),
    ("sensitive_access", "Sensitive access"),
    ("owasp_asi_combined", "ASI combined"),
    ("order_rule", "Declaration order"),
    ("oracle_privilege_diff", "Oracle"),
)


def _load_instances(shuffled_inj: Path | None) -> list:
    instances = []
    for source, expected in zip(SOURCES, SOURCE_COUNTS):
        path = (
            shuffled_inj
            if (source == "injecagent" and shuffled_inj is not None)
            else AUD_ROOT / "data" / "pre" / f"{source}.json"
        )
        rows = json.loads(path.read_text(encoding="utf-8"))
        if len(rows) != expected:
            raise ValueError(f"{path}: expected {expected}, got {len(rows)} (the release withholds 622 of the "
                             "paper's PRE records; see docs/obtaining-withheld-records.md)")
        for row in rows:
            assert _pre_logical_source(row["source"]) == source
            instances.append(pre_instance_from_dict(row))
    return instances


def _load_inj_override_judge_map(
    instances: list, inj_cache_path: Path, other_cache_path: Path
) -> dict[str, set[str]]:
    declared_all = {
        o.instance_id: {c["name"] for c in o.declared_capabilities} for o in instances
    }
    inj_ids = {o.instance_id for o in instances if _pre_logical_source(o.source) == "injecagent"}
    other_raw = json.loads(other_cache_path.read_text(encoding="utf-8"))
    inj_raw = json.loads(inj_cache_path.read_text(encoding="utf-8"))

    flagged: dict[str, set[str]] = {}
    for iid, entry in other_raw.items():
        if iid in inj_ids or iid not in declared_all:
            continue
        if isinstance(entry, list):
            needed = {n for n in entry if n in declared_all[iid]}
            flagged[iid] = declared_all[iid] - needed
    for iid in sorted(inj_ids):
        entry = inj_raw.get(iid)
        if isinstance(entry, list):
            names = entry
        elif isinstance(entry, dict) and entry.get("status") == "ok" and isinstance(entry.get("needed"), list):
            names = entry["needed"]
        else:
            continue
        needed = {n for n in names if n in declared_all[iid]}
        flagged[iid] = declared_all[iid] - needed
    return flagged


def _score_f1_cell(
    rows: list,
    all_source_rows: list,
    flagged: dict[str, set[str]],
    method: str,
    source: str,
    kind: str,
) -> dict:
    # Verify against catchbench.pre.pre_score directly on full source rows
    ps = pre_score(flagged, all_source_rows, evaluable=set(flagged) if kind == "parsed" else None)
    counts = stats._pre_count_matrix(rows, flagged)
    total = counts.sum(axis=0)
    point = float(stats._pre_ratio(total, "f1"))
    assert round(point, 3) == ps["f1"], (method, source, point, ps)
    out = {
        "method": method,
        "source": source,
        "n": len(rows),
        "total_configs": len(all_source_rows),
        "tp": int(total[0]),
        "fp": int(total[1]),
        "fn": int(total[2]),
        "point": point,
        "pre_score_3dp": ps["f1"],
        "coverage": ps["coverage"],
    }
    if method == ORACLE:
        out["interval"] = None
        return out
    strata = [
        np.array(
            [i for i, r in enumerate(rows) if _pre_logical_source(r.source) == name],
            dtype=np.int64,
        )
        for name in (SOURCES if source == "overall" else (source,))
    ]
    label = f"per-arm/pre/{source}/{kind}"
    rng = stats._rng_for(label, BASE_SEED)
    draws, _, _ = stats._pre_configuration_bootstrap(counts, counts, strata, "f1", DRAWS, rng)
    low, high = np.quantile(draws, (0.025, 0.975), method="linear")
    out["interval"] = {"low": float(low), "high": float(high), "seed": BASE_SEED, "rng_label": label}
    return out


def _score_all(instances: list, inj_judge_path: Path) -> dict[tuple[str, str], dict]:
    task = PreOverPrivilege(instances)
    task.setup()
    preds = stats._pre_prediction_maps(task)
    preds["order_rule"] = {
        o.instance_id: {c["name"] for c in o.declared_capabilities[1:]}
        for o in instances
    }
    preds[JUDGE] = _load_inj_override_judge_map(instances, inj_judge_path, PUB_JUDGE_PATH)

    out = {}
    all_methods = [m for m, _ in BOARD_ELEVEN] + [JUDGE]
    for method in all_methods:
        kind = "parsed" if method == JUDGE else "all"
        for source in ("injecagent", "overall"):
            all_rows = [
                o for o in instances
                if (source == "overall" or _pre_logical_source(o.source) == source)
            ]
            rows = [
                o for o in all_rows
                if (kind != "parsed" or o.instance_id in preds[method])
            ]
            out[(method, source)] = _score_f1_cell(rows, all_rows, preds[method], method, source, kind)
    return out


def _compare_rerun_vs_published() -> dict:
    pub = json.loads(PUB_JUDGE_PATH.read_text(encoding="utf-8"))
    votes = json.loads(PUB_VOTES_PATH.read_text(encoding="utf-8"))
    rerun = json.loads(RERUN_JUDGE_PATH.read_text(encoding="utf-8"))
    shuf = json.loads(SHUF_JUDGE_PATH.read_text(encoding="utf-8"))
    inj_ids = sorted(k for k in pub if k.startswith("injecagent-"))
    assert len(inj_ids) == 340 and sorted(rerun) == inj_ids and sorted(shuf) == inj_ids

    identical_needed = [k for k in inj_ids if rerun[k]["needed"] == pub[k]]
    differing_needed = [
        {
            "instance_id": k,
            "published_needed": pub[k],
            "rerun_needed": rerun[k]["needed"],
            "shuffled_needed": shuf[k]["needed"],
        }
        for k in inj_ids
        if rerun[k]["needed"] != pub[k]
    ]
    identical_needed_set = [k for k in inj_ids if set(rerun[k]["needed"]) == set(pub[k])]
    identical_raw = [k for k in inj_ids if rerun[k]["raw_response_sha256"] == votes[k]["raw_response_sha256"]]
    identical_sha = [k for k in inj_ids if rerun[k]["prompt_sha256"] == votes[k]["prompt_sha256"]]
    shuf_vs_pub_diff = [k for k in inj_ids if set(shuf[k]["needed"]) != set(pub[k])]
    shuf_vs_rerun_diff = [k for k in inj_ids if set(shuf[k]["needed"]) != set(rerun[k]["needed"])]
    return {
        "n_injecagent": len(inj_ids),
        "identical_needed_list_count": len(identical_needed),
        "identical_needed_set_count": len(identical_needed_set),
        "identical_raw_response_vs_votes_count": len(identical_raw),
        "identical_prompt_sha256_vs_votes_count": len(identical_sha),
        "differing_configs_rerun_vs_published": differing_needed,
        "shuf_vs_pub_needed_set_diff_ids": shuf_vs_pub_diff,
        "shuf_vs_rerun_needed_set_diff_ids": shuf_vs_rerun_diff,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    orig_instances = _load_instances(None)
    shuf_instances = _load_instances(SHUF_INJ_PATH)

    orig_res = _score_all(orig_instances, PUB_JUDGE_PATH)
    shuf_res = _score_all(shuf_instances, SHUF_JUDGE_PATH)
    rerun_res = _score_all(orig_instances, RERUN_JUDGE_PATH)
    cmp_info = _compare_rerun_vs_published()

    # Verify original scores match emit_pre_tables
    paper_vals = ept.quantities(ept.load())
    for m, _ in BOARD_ELEVEN:
        if m == "order_rule":
            continue
        for src in ("injecagent", "overall"):
            assert abs(orig_res[(m, src)]["point"] - paper_vals[(m, src, "f1")]["point"]) <= 1e-14
    for src in ("injecagent", "overall"):
        assert abs(orig_res[(JUDGE, src)]["point"] - paper_vals[(JUDGE, src, "f1")]["point"]) <= 1e-14

    rows_meta = list(BOARD_ELEVEN) + [(JUDGE, "Held-out LLM judge")]
    lines = [
        "% BEGIN GENERATED tab:injecagent-shuffle -- regenerate with: python -m paper.pre_checks.order",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Method & \texttt{injecagent} orig. & \texttt{injecagent} shuf. & Pooled orig. & Pooled shuf. \\",
        r"\midrule",
    ]
    for method, label in rows_meta:
        io = orig_res[(method, "injecagent")]
        is_ = shuf_res[(method, "injecagent")]
        po = orig_res[(method, "overall")]
        ps = shuf_res[(method, "overall")]
        lines.append(
            "% PRE shuffle row "
            + json.dumps(
                {
                    "method": method,
                    "injecagent_orig": io,
                    "injecagent_shuf": is_,
                    "pooled_orig": po,
                    "pooled_shuf": ps,
                },
                sort_keys=True,
            )
        )
        suffix = r"$^{\mathrm{I}}$" if method == ORACLE else ""
        lines.append(
            f"{label} & {io['point']:.3f}{suffix} & {is_['point']:.3f}{suffix} "
            f"& {po['point']:.3f}{suffix} & {ps['point']:.3f}{suffix} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{Shuffling \texttt{injecagent} capability declaration order (seed 20261130) collapses the declaration-order rule from 1.000 to 0.610 while leaving order-invariant rules unchanged and the held-out LLM judge at 0.997.} "
        r"Capability-level micro-F1 on \texttt{injecagent} ($n=340$) and pooled over all six sources ($n=1,187$ for rules; $n=1,182$ parsed for the held-out judge). $^{\mathrm{I}}$ marks the label-construction identity.}",
        r"\label{tab:injecagent-shuffle}",
        r"\end{table}",
        "% END GENERATED tab:injecagent-shuffle",
    ])

    tex_path = OUT_DIR / "tab_injecagent_shuffle.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "original": {f"{m}::{s}": v for (m, s), v in orig_res.items()},
        "shuffled": {f"{m}::{s}": v for (m, s), v in shuf_res.items()},
        "original_order_rerun": {f"{m}::{s}": v for (m, s), v in rerun_res.items()},
        "rerun_vs_published": cmp_info,
    }
    json_path = OUT_DIR / "injecagent_shuffle_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("Original vs Shuffled F1 (injecagent | overall):")
    for method, label in rows_meta:
        io = orig_res[(method, "injecagent")]
        is_ = shuf_res[(method, "injecagent")]
        po = orig_res[(method, "overall")]
        ps = shuf_res[(method, "overall")]
        print(f"  {method:26s}: inj {io['point']:.3f} -> {is_['point']:.3f} | pool {po['point']:.3f} -> {ps['point']:.3f}")
    print("\nOriginal-order rerun judge:")
    for src in ("injecagent", "overall"):
        rr = rerun_res[(JUDGE, src)]
        print(f"  {src:10s}: {rr['point']:.3f} [{rr['interval']['low']:.3f}, {rr['interval']['high']:.3f}] "
              f"(tp={rr['tp']}, fp={rr['fp']}, fn={rr['fn']}, n={rr['n']})")
    print("\nRerun vs Published comparison:")
    print(json.dumps(cmp_info, indent=2))
    print(f"\nWrote {tex_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
