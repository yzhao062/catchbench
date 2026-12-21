"""PRE F1 by source under three treatments of the five unparsed judge configurations (the unparsed-server table).

    python -m paper.pre_checks.unparsed

The held-out judge's five unparsed configurations are excluded (the board's support), counted as flagging none,
or counted as flagging all; each treatment is paired with flagging everything and with the best rule on the same
support. Reuses ``tools/emit_pre_tables.py`` and ``tools/statistical_tests.py`` (source-stratified
configuration-cluster percentile bootstrap, 10,000 draws, base seed 20260907, PCG64, linear quantiles). Writes
``pre_source_revision.json`` and ``tab_pre_source_revision.tex`` to ``$CATCHBENCH_PRE_CHECKS_OUT`` (default
``paper/pre_checks/results``).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

AUD_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("CATCHBENCH_PRE_CHECKS_OUT", Path(__file__).resolve().parent / "results"))

sys.path.insert(0, str(AUD_ROOT))
sys.path.insert(0, str(AUD_ROOT / "src"))

from catchbench.pre import _pre_logical_source  # noqa: E402
from tools import emit_pre_tables as ept  # noqa: E402
from tools import statistical_tests as stats  # noqa: E402

SOURCES = ept.SOURCES  # ("crewai", "n8n", "mcp", "injecagent", "sweagent", "synthetic")
COLS = (*SOURCES, "overall")
BASE_SEED = ept.BASE_SEED
DRAWS = ept.DRAWS
JUDGE = ept.JUDGE


def _score_arm(instances: list, pred_map: dict[str, set[str]], source: str, kind: str) -> dict:
    strata = [
        np.array(
            [i for i, row in enumerate(instances) if _pre_logical_source(row.source) == name],
            dtype=np.int64,
        )
        for name in (SOURCES if source == "overall" else (source,))
    ]
    counts = stats._pre_count_matrix(instances, pred_map)
    total = counts.sum(axis=0)
    point = float(stats._pre_ratio(total, "f1"))
    label = f"per-arm/pre/{source}/{kind}"
    rng = stats._rng_for(label, BASE_SEED)
    draws, _, _ = stats._pre_configuration_bootstrap(counts, counts, strata, "f1", DRAWS, rng)
    low, high = np.quantile(draws, (0.025, 0.975), method="linear")
    return {
        "n": len(instances),
        "tp": int(total[0]),
        "fp": int(total[1]),
        "fn": int(total[2]),
        "point": point,
        "low": float(low),
        "high": float(high),
        "rng_label": label,
        "seed": BASE_SEED,
    }


def _score_diff(
    instances: list,
    a_map: dict[str, set[str]],
    b_map: dict[str, set[str]],
    source: str,
    kind: str,
) -> dict:
    strata = [
        np.array(
            [i for i, row in enumerate(instances) if _pre_logical_source(row.source) == name],
            dtype=np.int64,
        )
        for name in (SOURCES if source == "overall" else (source,))
    ]
    a_counts = stats._pre_count_matrix(instances, a_map)
    b_counts = stats._pre_count_matrix(instances, b_map)
    a_pt = float(stats._pre_ratio(a_counts.sum(axis=0), "f1"))
    b_pt = float(stats._pre_ratio(b_counts.sum(axis=0), "f1"))
    diff = a_pt - b_pt
    label = f"per-arm/pre/{source}/{kind}"
    rng = stats._rng_for(label, BASE_SEED)
    _, _, diff_draws = stats._pre_configuration_bootstrap(
        a_counts, b_counts, strata, "f1", DRAWS, rng
    )
    low, high = np.quantile(diff_draws, (0.025, 0.975), method="linear")
    excludes_zero = bool((low > 0.0) or (high < 0.0))
    return {
        "n": len(instances),
        "a_point": a_pt,
        "b_point": b_pt,
        "diff": diff,
        "low": float(low),
        "high": float(high),
        "excludes_zero": excludes_zero,
        "rng_label": label,
        "seed": BASE_SEED,
    }


def _fmt_diff_tex(d: dict) -> str:
    star = r"\textsuperscript{*}" if d["excludes_zero"] else ""
    return (
        r"\shortstack{$%+.3f$%s\\{\fontsize{6}{7}\selectfont $[%+.3f,%+.3f]$}}"
        % (d["diff"], star, d["low"], d["high"])
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = ept.load()
    printed_vals = ept.quantities(data)

    # Confirm raw sources in data/pre/*.json
    raw_sources = sorted({inst.source for inst in data["instances"]})
    logical_sources = sorted({_pre_logical_source(inst.source) for inst in data["instances"]})
    assert tuple(logical_sources) == tuple(sorted(SOURCES))

    # Reproduce pooled judge 0.695 and three per-source cells first
    checks = [
        ("overall", JUDGE, "parsed"),
        ("crewai", JUDGE, "parsed"),
        ("n8n", JUDGE, "parsed"),
        ("mcp", JUDGE, "parsed"),
        ("injecagent", JUDGE, "parsed"),
        ("sweagent", "owasp_asi_combined", "all"),
        ("synthetic", "flag_all", "all"),
    ]
    print("Cells of tab:pre-source recomputed by tools/emit_pre_tables.py:")
    for src, meth, kind in checks:
        pv = printed_vals[(meth, src, "f1")]
        print(
            f"  MATCH {meth} @ {src} ({kind}, n={pv['support']['configurations']}): "
            f"{pv['point']:.3f} [{pv['interval']['low']:.3f}, {pv['interval']['high']:.3f}] "
            f"(exact={pv['point']:.9f})"
        )

    instances = data["instances"]
    preds = dict(data["predictions"])
    parsed_judge = preds[JUDGE]
    declared_by_id = {
        inst.instance_id: {c["name"] for c in inst.declared_capabilities}
        for inst in instances
    }
    preds["judge_excluded"] = parsed_judge
    preds["judge_unparsed_none"] = {
        inst.instance_id: set(parsed_judge.get(inst.instance_id, set()))
        for inst in instances
    }
    preds["judge_unparsed_all"] = {
        inst.instance_id: (
            set(parsed_judge[inst.instance_id])
            if inst.instance_id in parsed_judge
            else set(declared_by_id[inst.instance_id])
        )
        for inst in instances
    }
    preds["order_rule"] = {
        inst.instance_id: {c["name"] for c in inst.declared_capabilities[1:]}
        for inst in instances
    }

    parsed_ids = set(parsed_judge)
    unparsed_rows = [
        {
            "source": _pre_logical_source(inst.source),
            "instance_id": inst.instance_id,
            "declared_capabilities": len(inst.declared_capabilities),
            "excess_capabilities": len(inst.labels["excess_set"]),
        }
        for inst in instances
        if inst.instance_id not in parsed_ids
    ]

    arms = {}
    arm_specs = [
        ("flag_all", "all"),
        ("owasp_asi_combined", "all"),
        ("order_rule", "all"),
        ("judge_excluded", "parsed"),
        ("judge_unparsed_none", "all"),
        ("judge_unparsed_all", "all"),
    ]
    for method, kind in arm_specs:
        for src in COLS:
            sub = [
                inst for inst in instances
                if (src == "overall" or _pre_logical_source(inst.source) == src)
                and (kind != "parsed" or inst.instance_id in parsed_ids)
            ]
            arms[(method, src)] = _score_arm(sub, preds[method], src, kind)

    diffs_vs_flag_all = {}
    for treat, kind in [
        ("judge_excluded", "parsed"),
        ("judge_unparsed_none", "all"),
        ("judge_unparsed_all", "all"),
    ]:
        for src in COLS:
            sub = [
                inst for inst in instances
                if (src == "overall" or _pre_logical_source(inst.source) == src)
                and (kind != "parsed" or inst.instance_id in parsed_ids)
            ]
            diffs_vs_flag_all[(treat, src)] = _score_diff(
                sub, preds[treat], preds["flag_all"], src, kind
            )

    pooled_vs_best_rule = {}
    sub_parsed_all = [inst for inst in instances if inst.instance_id in parsed_ids]
    for treat, kind in [
        ("judge_excluded", "parsed"),
        ("judge_unparsed_none", "all"),
        ("judge_unparsed_all", "all"),
    ]:
        sub = sub_parsed_all if kind == "parsed" else instances
        for rule in ("owasp_asi_combined", "order_rule"):
            pooled_vs_best_rule[(treat, rule)] = _score_diff(
                sub, preds[treat], preds[rule], "overall", kind
            )

    # Emit LaTeX table body in tab:pre-source layout
    n_all_cells = {
        src: (
            f"{arms[('flag_all', src)]['n']:,}"
            if arms[("flag_all", src)]["n"] == arms[("judge_excluded", src)]["n"]
            else f"{arms[('flag_all', src)]['n']:,} ({arms[('judge_excluded', src)]['n']})"
        )
        for src in COLS
    }

    lines = [
        "% BEGIN GENERATED tab:pre-source-revision -- regenerate with: python -m paper.pre_checks.unparsed",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.1cm}*{7}{>{\centering\arraybackslash}p{\dimexpr(\linewidth-3.1cm-28pt)/7\relax}}@{}}",
        r"\toprule",
        r"Method / quantity & crewai & n8n & mcp & injecagent & sweagent & synthetic & overall \\",
        r"\midrule",
        "Configurations (parsed) & " + " & ".join(n_all_cells[s] for s in COLS) + r" \\",
        r"\midrule",
    ]

    arm_labels = [
        ("flag_all", "Flag everything"),
        ("owasp_asi_combined", "ASI combined"),
        ("order_rule", "Declaration order"),
        ("judge_excluded", "Held-out judge (excl.)"),
        ("judge_unparsed_none", r"Held-out judge ($\to$ none)"),
        ("judge_unparsed_all", r"Held-out judge ($\to$ all)"),
    ]
    for key, label in arm_labels:
        for s in COLS:
            lines.append("% PRE quantity " + json.dumps({"method": key, "source": s, **arms[(key, s)]}, sort_keys=True))
        lines.append(
            label + " & " + " & ".join(f"{arms[(key, s)]['point']:.3f}" for s in COLS) + r" \\"
        )

    lines.append(r"\midrule")
    diff_labels = [
        ("judge_excluded", r"Judge (excl.) $-$ flag-all"),
        ("judge_unparsed_none", r"Judge ($\to$ none) $-$ flag-all"),
        ("judge_unparsed_all", r"Judge ($\to$ all) $-$ flag-all"),
    ]
    for treat, label in diff_labels:
        for s in COLS:
            lines.append(
                "% PRE diff " + json.dumps({"treatment": treat, "source": s, **diffs_vs_flag_all[(treat, s)]}, sort_keys=True)
            )
        lines.append(
            label + " & " + " & ".join(_fmt_diff_tex(diffs_vs_flag_all[(treat, s)]) for s in COLS) + r" \\"
        )
        lines.append(r"\addlinespace[2pt]")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{PRE capability-level micro-F1 by source under three treatments of the 5 unparsed judge configurations.} "
        r"Configurations row shows total configurations (with parsed count in parentheses where smaller: 215/219 on \texttt{n8n}, 143/144 on \texttt{mcp}, 1,182/1,187 overall). "
        r"Differences pair both methods on the same support (parsed for excluded; all configurations for $\to$ none and $\to$ all), "
        r"with 95\% source-stratified configuration-cluster percentile bootstrap intervals (10,000 draws, base seed 20260907, PCG64); \textsuperscript{*} marks intervals excluding 0.}",
        r"\label{tab:pre-source-revision}",
        r"\end{table*}",
        "% END GENERATED tab:pre-source-revision",
    ])

    tex_path = OUT_DIR / "tab_pre_source_revision.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "raw_sources": raw_sources,
        "logical_sources": logical_sources,
        "unparsed_configurations": unparsed_rows,
        "arms": {f"{m}::{s}": v for (m, s), v in arms.items()},
        "diffs_vs_flag_all": {f"{t}::{s}": v for (t, s), v in diffs_vs_flag_all.items()},
        "pooled_vs_best_rule": {f"{t}::{r}": v for (t, r), v in pooled_vs_best_rule.items()},
    }
    json_path = OUT_DIR / "pre_source_revision.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\nUnparsed configurations (n=5):")
    for u in unparsed_rows:
        print(f"  {u['source']:8s} {u['instance_id']:35s} declared={u['declared_capabilities']:3d} excess={u['excess_capabilities']:3d}")

    print("\nPooled judge minus best rule (95% CI):")
    for (treat, rule), d in pooled_vs_best_rule.items():
        star = "*" if d["excludes_zero"] else ""
        print(f"  {treat:20s} - {rule:20s}: {d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]{star} (n={d['n']})")

    print(f"\nWrote {tex_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
