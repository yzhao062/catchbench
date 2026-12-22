"""Emit the PRE source table from committed configuration records and fixed predictions.

The six ``data/pre/<source>.json`` files retain configuration identities, sources,
capabilities, labels, and scanner inputs. The held-out predictions are in
``data/pre/llm_judge_method/llama-3.3-70b.json``. Three existing marginal precision
intervals come from ``tools/statistical_tests_results.json`` and keep their seed.
Everything else is computed with the released prediction and count functions,
without refitting or API calls. Thus the artifact reproduces the numbers without
depending on a console session or inverting a rounded paper cell.

The 2026-09-07 per-arm determination fixes the support, source order, zero
denominator convention, and RNG labels. Each method and metric resets its stream.
The existing bootstrap helper also fixes the draw order (batches of 500, then
sources in the declared order). JSON comments record the full-precision
quantities, input hashes and record selectors.

The table also scores the declaration-order rule, which flags every capability after
the first declared one (the rule that decides ``injecagent``), and two paired
contrasts per source: the rule against flagging everything, and the held-out judge
against the rule on the configurations the judge parsed. ``--order-json`` writes
these quantities for the source figure, and ``--check`` compares the paper's copy.

Usage::

    python tools/emit_pre_tables.py
    python tools/emit_pre_tables.py --order-json <paper-directory>/figure/pre_order_rule.json
    python tools/emit_pre_tables.py --check --paper <paper-directory>

The default is the delimited LaTeX block on stdout. ``--check`` also accepts
``CATCHBENCH_PAPER_DIR`` and compares the block's UTF-8 bytes, including
whitespace and line endings, and the figure's order-rule file byte for byte.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import statistical_tests as stats
from catchbench.pre import PreOverPrivilege, _pre_logical_source, pre_instance_from_dict

BASE_SEED = 20260907
DRAWS = 10_000
SOURCES = ("crewai", "n8n", "mcp", "injecagent", "sweagent", "synthetic")
SOURCE_COUNTS = (298, 219, 144, 340, 130, 56)
PARSED_COUNTS = (298, 215, 143, 340, 130, 56)
METRICS = ("precision", "recall", "f1")
JUDGE = stats.PRE_JUDGE_METHOD
ORACLE = "oracle_privilege_diff"
FLAG = "flag_all"
ORDER = "declaration_order"
SOURCE_METHODS = stats.PRE_METHOD_ORDER
TABLE_METHODS = (*SOURCE_METHODS[:2], ORDER, *SOURCE_METHODS[2:])
CONTRASTS = {"order_minus_flag": (ORDER, FLAG), "judge_minus_order": (JUDGE, ORDER)}
LABELS = ("tab:pre-source",)
APPENDIX = "09_appendix.tex"
SECTION_START = r"\section{Before the Run: \PRE Diagnostics}"
SECTION_END = r"\section{During the Run: Early Signal and the Retrospective Control}"
ORDER_JSON = "figure/pre_order_rule.json"
NAMES = dict(zip(SOURCE_METHODS, (
    "Flag everything", "Flag none", "Risky permissions", "Excess permissions",
    "Excess functionality", "Privilege escalation", "Unrequested impact",
    "Sensitive access", "ASI combined", "Oracle", "Held-out LLM judge",
)))
NAMES[ORDER] = "Declaration order"


def markers(label: str) -> tuple[str, str]:
    return (f"% BEGIN GENERATED {label} -- regenerate with: python tools/emit_pre_tables.py",
            f"% END GENERATED {label}")


def load() -> dict:
    """Read the exact six sources, retaining each file's original record order."""
    instances, files = [], {}
    for source, expected in zip(SOURCES, SOURCE_COUNTS):
        name = f"data/pre/{source}.json"
        # The paper's tables score all 1187 configurations. The release ships 565 of them (the authored
        # records and the third-party records with a retrieved open licence), so these tables need the
        # withheld records rebuilt first.
        withheld_note = "the release withholds 622 of the paper's PRE records; see docs/obtaining-withheld-records.md"
        if not (ROOT / name).is_file():
            raise FileNotFoundError(f"{name} is not in this tree: {withheld_note}")
        raw = (ROOT / name).read_bytes()
        rows = json.loads(raw)
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected} configurations, got {len(rows)} ({withheld_note})")
        for row in rows:
            if _pre_logical_source(row["source"]) != source:
                raise ValueError(f"{name}: unexpected source {row['source']!r}")
            instances.append(pre_instance_from_dict(row))
        files[name] = hashlib.sha256(raw).hexdigest()
    if len({row.instance_id for row in instances}) != sum(SOURCE_COUNTS):
        raise ValueError("PRE configuration instance_id values are not unique")
    for name in ("data/pre/llm_judge_method/llama-3.3-70b.json",
                 "tools/statistical_tests_results.json"):
        files[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    task = PreOverPrivilege(instances)
    predictions = stats._pre_prediction_maps(task)
    parsed_counts = tuple(sum(row.instance_id in predictions[JUDGE]
                              for row in instances if _pre_logical_source(row.source) == source)
                          for source in SOURCES)
    if parsed_counts != PARSED_COUNTS:
        raise ValueError(f"judge parsed support changed: {parsed_counts}, expected {PARSED_COUNTS}")
    if any(predictions[ORACLE][row.instance_id] != set(row.labels["excess_set"])
           for row in instances):
        raise ValueError("oracle no longer equals the label construction identity")
    predictions[ORDER] = {row.instance_id: {cap["name"] for cap in row.declared_capabilities[1:]}
                          for row in instances}
    record = json.loads((ROOT / "tools/statistical_tests_results.json").read_bytes())
    provenance = {
        "source_files_sha256": files,
        "corpus_revision": "sha256:" + hashlib.sha256(json.dumps(
            {name: digest for name, digest in files.items() if name.startswith("data/pre/")},
            sort_keys=True).encode()).hexdigest(),
        "identity_selectors": ["data/pre/<source>.json::$[*].instance_id",
                               "data/pre/<source>.json::$[*].source"],
        "input_selectors": ["$[*].labels.excess_set", "$[*].declared_capabilities[*].name",
                            "$[*].declared_capabilities[*].permission_level", "$[*].spec_tokens",
                            "$[*].spec_token_overrides", "$[*].minimal_reference"],
        "judge_selector": "data/pre/llm_judge_method/llama-3.3-70b.json::$[instance_id]",
        "source_order": list(SOURCES), "order_within_source": "original JSON array order",
        "prediction_function": "tools/statistical_tests.py::_pre_prediction_maps",
        "order_rule": "$[*].declared_capabilities[1:].name flagged as excess",
        "score_fold_seeds": [], "refit": False,
    }
    return {"instances": instances, "predictions": predictions,
            "record": record, "provenance": provenance}


def support(data: dict, method: str, source: str) -> tuple[list, list[np.ndarray]]:
    rows = [row for row in data["instances"]
            if (source == "overall" or _pre_logical_source(row.source) == source)
            and (method != JUDGE or row.instance_id in data["predictions"][method])]
    strata = [np.array([i for i, row in enumerate(rows)
                        if _pre_logical_source(row.source) == name], dtype=np.int64)
              for name in (SOURCES if source == "overall" else (source,))]
    return rows, strata


def quantities(data: dict) -> dict:
    """Compute each unique cell once, reusing overall F1 across the two tables."""
    out = {}
    for method in (*SOURCE_METHODS, ORDER):
        for source in (*SOURCES, "overall"):
            rows, strata = support(data, method, source)
            counts = stats._pre_count_matrix(rows, data["predictions"][method])
            for metric in (METRICS if source == "overall" else ("f1",)):
                key = (method, source, metric)
                point = float(stats._pre_ratio(counts.sum(axis=0), metric))
                q = {"point": point, "metric": metric, "method": method, "source": source,
                     "support": {"configurations": len(rows),
                                 "kind": "parsed" if method == JUDGE else "all",
                                 "source_counts": dict(zip(
                                     SOURCES if source == "overall" else (source,),
                                     map(len, strata)))}}
                out[key] = q
                if method == ORACLE:
                    q.update(interval=None, exemption="construction identity")
                    continue
                label = f"per-arm/pre/{source}/{q['support']['kind']}"
                seed, draws = BASE_SEED, DRAWS
                recorded = (source == "overall" and metric == "precision"
                            and method in stats.PRE_NARROW_RULES)
                if recorded:
                    label = f"pre.precision.{method}.vs.base_rate"
                    matches = [(i, c) for i, c in enumerate(data["record"]["claims"])
                               if c["id"] == label]
                    if len(matches) != 1:
                        raise ValueError(f"expected exactly one recorded interval for {label}")
                    index, claim = matches[0]
                    if not np.isclose(point, claim["estimate"]["a"], rtol=0, atol=1e-14):
                        raise ValueError(f"{label}: recorded precision disagrees with configuration counts")
                    interval = dict(claim["precision_interval"])
                    seed = data["record"]["settings"]["random_seed"]
                    draws = data["record"]["settings"]["bootstrap_replicates"]
                    q["record_selector"] = (
                        f"tools/statistical_tests_results.json::$.claims[{index}].precision_interval")
                rng = stats._rng_for(label, seed)
                rng_seed = int(rng.bit_generator.seed_seq.entropy)
                if not recorded:
                    values, _, _ = stats._pre_configuration_bootstrap(
                        counts, counts, strata, metric, DRAWS, rng)
                    low, high = np.quantile(values, (0.025, 0.975), method="linear")
                    interval = {"low": float(low), "high": float(high), "level": 0.95,
                                "method": "source-stratified configuration-cluster percentile bootstrap",
                                "axis": "configuration-cluster sampling"}
                interval.update(draws=draws, usable_draws=draws, discarded_draws=0,
                                seed=seed, rng_label=label, rng_seed=rng_seed,
                                rng_engine="PCG64", quantile_method="linear",
                                zero_denominator=0,
                                empirical_degenerate=interval["low"] == interval["high"])
                q["interval"] = interval
    for name, (a, b) in CONTRASTS.items():
        for source in (*SOURCES, "overall"):
            rows, strata = support(data, JUDGE if JUDGE in (a, b) else a, source)
            ca = stats._pre_count_matrix(rows, data["predictions"][a])
            cb = stats._pre_count_matrix(rows, data["predictions"][b])
            point = float(stats._pre_ratio(ca.sum(axis=0), "f1")
                          - stats._pre_ratio(cb.sum(axis=0), "f1"))
            label = f"{name}/pre/{source}"
            rng = stats._rng_for(label, BASE_SEED)
            rng_seed = int(rng.bit_generator.seed_seq.entropy)
            _, _, diff = stats._pre_configuration_bootstrap(ca, cb, strata, "f1", DRAWS, rng)
            low, high = np.quantile(diff, (0.025, 0.975), method="linear")
            out[name, source, "f1"] = {
                "point": point, "metric": "f1", "contrast": name, "a": a, "b": b,
                "source": source,
                "support": {"configurations": len(rows),
                            "kind": "parsed" if JUDGE in (a, b) else "all"},
                "interval": {"low": float(low), "high": float(high), "level": 0.95,
                             "method": "paired source-stratified configuration-cluster "
                                       "percentile bootstrap",
                             "axis": "configuration-cluster sampling", "draws": DRAWS,
                             "seed": BASE_SEED, "rng_label": label, "rng_seed": rng_seed,
                             "rng_engine": "PCG64", "quantile_method": "linear"},
                "resolved": bool(low > 0 or high < 0)}
    return out


def _json_comment(name: str, value: dict) -> str:
    return "% " + name + " " + json.dumps(value, sort_keys=True, separators=(",", ":"))


def _cell(q: dict) -> str:
    point = f"{q['point']:.3f}"
    return point + r"$^{\mathrm{I}}$" if q["interval"] is None else point


def _order_cell(values: dict, source: str) -> str:
    cell = _cell(values[ORDER, source, "f1"])
    lead = values["order_minus_flag", source, "f1"]
    return cell + r"$^{*}$" if lead["resolved"] and lead["point"] > 0 else cell


def _contrast_cell(q: dict) -> str:
    return "$%s%.3f%s$" % ("+" if q["point"] >= 0 else "-", abs(q["point"]),
                            "^{*}" if q["resolved"] else "")


CAPTION = (
    r"\caption{\textbf{PRE capability-level micro-F1 by source: the declaration-order rule beats "
    r"flagging everything on four sources, and the held-out judge leads that rule by a resolved "
    r"margin on \texttt{n8n}, \texttt{mcp}, and \texttt{synthetic}.} Each cell pools true "
    r"positives, false positives, and false negatives over the source's capabilities, and "
    r"$^{\mathrm{I}}$ marks a construction identity. The declaration-order rule flags every "
    r"capability after the first declared one, and a star on its row marks a lead over flagging "
    r"everything. The last row is the judge's F1 minus the rule's on the configurations the "
    r"judge parsed, and a star there marks a resolved difference. Stars mark paired 95\% "
    r"configuration-cluster bootstrap intervals that exclude zero. The held-out judge and the last "
    r"row use the 1182 parsed configurations. All other rows use 1187.}"
)


def tables(data: dict, values: dict | None = None) -> dict[str, str]:
    values = quantities(data) if values is None else values
    label = LABELS[0]
    columns = (*SOURCES, "overall")
    begin, end = markers(label)
    n = len(columns)
    width = rf"\dimexpr(\linewidth-2.35cm-{4*n}pt)/{n}\relax"
    lines = [begin, _json_comment("PRE provenance", data["provenance"]),
             r"\begin{table*}[t]", r"\centering", r"\scriptsize",
             r"\setlength{\tabcolsep}{2pt}", r"\renewcommand{\arraystretch}{1.15}",
             r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.35cm}*{" + str(n)
             + r"}{>{\centering\arraybackslash}p{" + width + r"}}@{}}",
             r"\toprule", "Method & " + " & ".join(columns) + r" \\", r"\midrule"]
    for method in TABLE_METHODS:
        for source in columns:
            lines.append(_json_comment("PRE quantity", values[method, source, "f1"]))
        if method == ORDER:
            for source in columns:
                lines.append(_json_comment("PRE contrast", values["order_minus_flag", source, "f1"]))
            cells = [_order_cell(values, source) for source in columns]
        else:
            cells = [_cell(values[method, source, "f1"]) for source in columns]
        lines.append(NAMES[method] + " & " + " & ".join(cells) + r" \\")
    for source in columns:
        lines.append(_json_comment("PRE contrast", values["judge_minus_order", source, "f1"]))
    lines.extend([r"\midrule", "Judge minus order & " + " & ".join(
        _contrast_cell(values["judge_minus_order", source, "f1"]) for source in columns) + r" \\"])
    lines.extend([r"\bottomrule", r"\end{tabular}", CAPTION,
                  r"\label{" + label + "}", r"\end{table*}", end])
    return {label: "\n".join(lines)}


def order_record(values: dict) -> str:
    """The order-rule quantities the PRE source figure draws, as stable JSON text."""
    out = {"rule": "flag every capability after the first declared one", "sources": {}}
    for source in (*SOURCES, "overall"):
        entry = {"order_f1": values[ORDER, source, "f1"]["point"],
                 "flag_f1": values[FLAG, source, "f1"]["point"]}
        for name in CONTRASTS:
            q = values[name, source, "f1"]
            entry[name] = {"point": q["point"], "low": q["interval"]["low"],
                           "high": q["interval"]["high"], "resolved": q["resolved"],
                           "configurations": q["support"]["configurations"]}
        out["sources"][source] = entry
    return json.dumps(out, indent=1, sort_keys=True) + "\n"


def _marker_span(text: str, marker: str) -> tuple[int, int]:
    matches = list(re.finditer(rf"(?m)^[ \t]*{re.escape(marker)}[ \t]*\r?$", text))
    if len(matches) != 1:
        raise ValueError(f"marker {marker!r} appears {len(matches)} times, expected once")
    match = matches[0]
    return match.start(), match.end()


def check(paper: Path, generated: dict[str, str], order_json: str | None = None) -> int:
    findings = []
    path = paper / APPENDIX
    if not path.is_file():
        findings.append(f"{APPENDIX}: missing required file")
    else:
        whole = path.read_bytes().decode("utf-8")
        bounds = None
        try:
            start_at, end_at = (_marker_span(whole, marker)[0]
                                for marker in (SECTION_START, SECTION_END))
            if not start_at < end_at:
                raise ValueError("PRE section boundaries are out of order")
            bounds = ((start_at, end_at),)
            if r"\iffalse" in whole[start_at:end_at]:
                raise ValueError("a TeX conditional hides part of the PRE section")
        except ValueError as error:
            findings.append(f"{APPENDIX}: {error}")
        for i, label in enumerate(LABELS):
            try:
                start, _ = _marker_span(whole, markers(label)[0])
                stop_start, stop = _marker_span(whole, markers(label)[1])
                if stop_start < start:
                    raise ValueError(f"{label}: end marker precedes begin marker")
                if bounds is not None and not bounds[i][0] < start < stop < bounds[i][1]:
                    raise ValueError(f"{label}: block is outside its required PRE section")
            except ValueError as error:
                findings.append(f"{APPENDIX}: {error}")
                continue
            actual, wanted = whole[start:stop], generated[label]
            if actual != wanted:
                delta = "\n".join(difflib.unified_diff(
                    actual.splitlines(), wanted.splitlines(),
                    fromfile=f"paper/{label}", tofile=f"generated/{label}", lineterm="", n=1))
                if not delta:
                    delta = "line-ending bytes differ (generated blocks use LF)"
                findings.append(f"{APPENDIX}: {label} differs from generated block\n{delta}")
    if order_json is not None:
        target = paper / ORDER_JSON
        if not target.is_file() or target.read_bytes() != order_json.encode("utf-8"):
            findings.append(f"{ORDER_JSON}: missing or differs from the generated order-rule record")
    for finding in findings:
        print("STALE " + finding)
    if findings:
        print(f"{len(findings)} staleness finding(s). Regenerate with: python tools/emit_pre_tables.py")
        if any(f.startswith(ORDER_JSON) for f in findings):
            print(f"and: python tools/emit_pre_tables.py --order-json {paper / ORDER_JSON}")
        return 1
    print("paper is current: tab:pre-source" + (f" and {ORDER_JSON}" if order_json is not None else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="check the generated PRE block and the figure's order-rule file")
    parser.add_argument("--paper", default=os.environ.get("CATCHBENCH_PAPER_DIR"),
                        help="paper directory (or set CATCHBENCH_PAPER_DIR)")
    parser.add_argument("--order-json", type=Path,
                        help="write the order-rule record that the PRE source figure reads")
    args = parser.parse_args(argv)
    if args.check and not args.paper:
        parser.error("--check needs --paper <dir> or CATCHBENCH_PAPER_DIR")
    data = load()
    values = quantities(data)
    generated = tables(data, values)
    if args.check:
        return check(Path(args.paper), generated, order_record(values))
    if args.order_json:
        args.order_json.write_text(order_record(values), encoding="utf-8")
        return 0
    sys.stdout.buffer.write(("\n\n".join(generated.values()) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
