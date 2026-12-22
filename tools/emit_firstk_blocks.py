"""Regenerate every fold-based block of the manuscript on the first-k folds, from this repository alone.

The manuscript scores every SWE-Gym and tau-bench detection and early-warning reader on one fixed set of
five folds (``data/firstk/folds.json``; see ``catchbench.firstk``). This tool prints, from the values
record that ``tools/firstk_values.py`` writes and the shipped caches, each block the manuscript includes
on those numbers:

==================  =============================================  =========================================
block               manuscript location                            other inputs
==================  =============================================  =========================================
board               figure/board.txt (the figure scripts' input)    tests/golden/board.txt, the 20-seed sweep
table2              Table 2, tab:boards, the six content rows       the board above, data/firstk/e1_live.json
stats_json          figure/statistical_tests_results.json           tools/statistical_tests_results.json
all_contrasts       tab:all-contrasts (41 of the 140 rows)          tools/emit_stats_table.py, layout.json
core_contrasts      tab:core-contrasts
live_stream         tab:live-stream with tab:live-stream-tau
det                 tab:det
size_control        figure/live_size_control_block.txt (Figure 2)
pygod_seeds         the twenty-seed PyGOD record on the first-k folds
==================  =============================================  =========================================

Usage (no model call, no network; GRADE and torch are needed only with ``--recompute``)::

    python tools/emit_firstk_blocks.py --recompute          # refit, rewrite the record, write every block (the one command)
    python tools/emit_firstk_blocks.py                      # write every block to data/firstk/blocks/
    python tools/emit_firstk_blocks.py --print core_contrasts
    python tools/emit_firstk_blocks.py --check --paper <manuscript directory>

``--check`` compares each block with the manuscript's own copy, exits 1 on any difference, and prints the
differing lines. The ``BEGIN GENERATED`` marker line is compared too and reported as ``STALE <block> marker``,
so a manuscript that names another regeneration command there is out of date even when no number moved.
``CATCHBENCH_PAPER_DIR`` supplies ``--paper``.

Where each number comes from. The supervised entrants are fitted by the classes of this package under the
injected folds. The label-free entrants and the PyGOD seeds are saved score vectors scored by the same
within-fold pairs. Table 2's two Early-warning rows read the E1 record (seven-prefix means of the readers
that see only the first k steps). The 41-row table prints the same hand-filtered subset the manuscript
prints, with the prose of ``data/firstk/layout.json``.
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import emit_boards_table as EB  # noqa: E402
import emit_stats_table as ES  # noqa: E402

DATA = ROOT / "data" / "firstk"
BLOCKS_DIR = DATA / "blocks"
COMMAND = "python tools/emit_firstk_blocks.py"
FRACS = ("25", "50", "75", "100")
METHOD_FIRSTK = "paired cluster bootstrap on the first-k folds"
METHOD_FIRSTK_BAR = "cluster bootstrap on the first-k folds"  # one arm against the fixed 0.70 bar
AXIS = {"swegym": "run-level sampling", "tau": "task-cluster resampling"}
AXIS_BOTH = "run-level sampling on SWE-Gym, task-cluster resampling on tau-bench"
POST_ORDER = ["random", "size (flat)", "pyod-flatten (ECOD)", "pygod (graph AD)", "guardian (recon-AE)",
              "auditable (size+deps)", "full", "g-safeguard (sup GNN)", "pyod-iforest", "pyod-knn",
              "pyod-lof", "pyod-copod", "pyod-hbos", "pygod-conad", "pygod-anomalydae", "pygod-gaan"]
PYGOD = ("pygod (graph AD)", "pygod-conad", "pygod-anomalydae", "pygod-gaan")
SEEDS = tuple(range(20))
CORPUS_PRINT = {"swegym": "SWE-Gym", "tau": "tau-bench"}


def f3(x: float) -> str:
    return f"{x:.3f}"


def rounded(o, nd: int):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: rounded(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [rounded(v, nd) for v in o]
    return o


# ---------------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------------

def values() -> dict:
    return json.loads((DATA / "firstk_values.json").read_text(encoding="utf-8"))


def e1_live() -> dict:
    return json.loads((DATA / "e1_live.json").read_text(encoding="utf-8"))


def layout() -> dict:
    return json.loads((DATA / "layout.json").read_text(encoding="utf-8"))


PAPER_PRE_BOARD = ROOT / "paper" / "pre_checks" / "golden" / "pre_board_paper.txt"


def golden_board() -> str:
    """tests/golden/board.txt with the paper's PRE block in place of the shipped one.

    The release ships 565 of the paper's PRE records (data/pre/RELEASE_SPLIT.json), so the golden board's PRE block
    scores 565 configurations. The manuscript's board scores all 1187, and this block is that board's
    figure input, so the PRE corpus line and the two PRE tables come from
    ``paper/pre_checks/golden/pre_board_paper.txt``, the PRE block of the board before the split. The
    POST, LIVE, and Gold blocks are the golden board's own.
    """
    text = EB.BOARD.read_text(encoding="utf-8")
    corpus, multi, by_source = PAPER_PRE_BOARD.read_text(encoding="utf-8").rstrip("\n").split("\n\n")
    lines = text.split("\n")

    def replace(start: int, new: str) -> None:
        end = start
        while end < len(lines) and lines[end] != "":
            end += 1
        lines[start:end] = new.split("\n")

    for title, new in (("[PRE] pre_over_privilege :: F1 by source", by_source),
                       ("[PRE] pre_over_privilege :: multi", multi)):
        replace(lines.index(title), new)
    lines[next(i for i, line in enumerate(lines) if line.startswith("PRE over_privilege:"))] = corpus
    return "\n".join(lines)


def seed_record() -> dict:
    """The twenty-seed PyGOD record on the first-k folds: within-fold and pooled AUC of every seed's saved
    score vector, with the mean, the population standard deviation, and the extremes over the seeds."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from catchbench import firstk, firstk_metrics as fm

    spec = firstk.load_spec()
    record = {"metadata": {"protocol": firstk.PROTOCOL, "seeds": list(SEEDS),
                           "source": "data/firstk/scores/pygod_seed_<corpus>.npz (one score vector per detector and seed)",
                           "folds_sha256": firstk.sha256_of(firstk.folds_path()),
                           "note": ("roc_auc is the within-fold AUC on the first-k folds; pooled_roc_auc is the "
                                    "board's earlier pooled AUC of the same vectors; std is the population "
                                    "standard deviation over the seeds")},
              "detection": {}}

    def stats(vals):
        a = np.asarray(vals, dtype=float)
        return {"max": float(a.max()), "mean": float(a.mean()), "min": float(a.min()), "std": float(a.std(ddof=0)),
                "values": [float(v) for v in vals]}

    for corpus in firstk.CORPORA:
        entry = spec["corpora"][corpus]
        y = np.asarray(entry["labels"])
        fold = np.asarray(entry["fold"])
        z = firstk.load_scores_npz(firstk.scores_dir() / f"pygod_seed_{corpus}.npz", corpus=corpus)
        dets = {}
        for det in PYGOD:
            tag = det.replace(" ", "_").replace("(", "").replace(")", "")
            within, pooled = [], []
            for s in SEEDS:
                v = z[f"{corpus}__{tag}__{s}"]
                within.append(fm.within_fold_auc(y, v, fold))
                pooled.append(float(roc_auc_score(y, v)))
            dets[det] = {"roc_auc": stats(within), "pooled_roc_auc": stats(pooled),
                         "seeds": {str(s): {"roc_auc": within[s], "pooled_roc_auc": pooled[s]} for s in SEEDS}}
        record["detection"][corpus] = {"runs": int(len(y)), "failed": int(y.sum()), "detectors": dets}
    return record


# ---------------------------------------------------------------------------------------------------
# the board (figure/board.txt)
# ---------------------------------------------------------------------------------------------------

def _live_cells(v: dict, corpus: str, name: str) -> list[float]:
    return [v["live"][corpus]["fractions"][f][name]["auc"] for f in FRACS]


def _signed_ci(d: dict) -> str:
    return f"{d['diff']:+.3f} (95% CI [{f3(d['ci_low'])}, {f3(d['ci_high'])}]"


def reading_detection(v: dict) -> str:
    s, t = v["core_contrasts"]["swegym"]["linear"], v["core_contrasts"]["tau"]["linear"]
    return ("- Detection (SWE-Gym, tau-bench): the question is whether the dependency structure predicts failure "
            "beyond run size and counts; compare 'auditable (size+deps)' against 'size (flat)', which reads size "
            "and event counts. The paired within-fold ROC-AUC difference on the first-k folds is "
            f"{s['diff']:+.3f} on SWE-Gym (95% CI [{f3(s['ci_low'])}, {f3(s['ci_high'])}], paired cluster "
            f"bootstrap) and {t['diff']:+.3f} on tau-bench (95% CI [{f3(t['ci_low'])}, {f3(t['ci_high'])}], "
            "task-cluster bootstrap), so each estimate equals the difference of the displayed board cells.")


def reading_arena(v: dict, seeds: dict) -> str:
    def span(corpus):
        e = v["post"][corpus]["entrants"]
        a = [e[d]["auc"] for d in PYGOD]
        return f3(min(a)), f3(max(a))

    means = [seeds["detection"]["swegym"]["detectors"][d]["roc_auc"]["mean"] for d in PYGOD]
    swe = v["post"]["swegym"]["entrants"]
    top = max(PYGOD, key=lambda d: swe[d]["auc"])
    top_name = {"pygod (graph AD)": "DOMINANT", "pygod-conad": "CONAD", "pygod-anomalydae": "AnomalyDAE",
                "pygod-gaan": "GAAN"}[top]
    cc = v["core_contrasts"]["swegym"]
    gs = v["post"]["swegym"]["entrants"]["g-safeguard (sup GNN)"]["auc"]
    (s_lo, s_hi), (t_lo, t_hi) = span("swegym"), span("tau")
    return ("- Unsupervised AD arena (PyOD flat vs PyGOD graph): after the batching repair (see "
            f"graph_ad.flat_disconnected), the single-seed PyGOD family spans {s_lo} to {s_hi} on SWE-Gym and "
            f"{t_lo} to {t_hi} on tau-bench, and DOMINANT stays below the position prior on Who&When "
            f"localization. The SWE-Gym maximum is {top_name}, one initialization; over twenty initialization seeds the "
            f"means of the four PyGOD detectors run from {f3(min(means))} to {f3(max(means))} on SWE-Gym. On "
            f"SWE-Gym, the task-aware structural method minus ECOD is {_signed_ci(cc['auditable_vs_ecod'])}) and "
            f"minus GUARDIAN is {_signed_ci(cc['auditable_vs_guardian'])}), using paired cluster-bootstrap "
            f"intervals on the first-k folds. G-Safeguard appears here as the supervised graph comparator "
            f"({f3(gs)} displayed).")


def reading_live(v: dict) -> str:
    def four(corpus, name):
        c = [f3(x) for x in _live_cells(v, corpus, name)]
        return f"{c[0]}, {c[1]}, {c[2]}, and {c[3]}"

    tau = {n: v["live"]["tau"]["fractions"]["100"][n]["auc"]
           for n in ("full", "auditable (size+deps)", "size (flat)", "pyod (ECOD)", "dep-span (online)")}
    nonrandom = ("full", "auditable (size+deps)", "size (flat)", "pyod (ECOD)", "dep-span (online)")
    if any(x >= 0.70 for n in nonrandom for x in _live_cells(v, "tau", n)):
        raise SystemExit("a tau-bench LIVE cell reaches 0.70, so the sentence 'all five nonrandom entrants "
                         "display ROC-AUC below 0.70' would be false")
    line = v["live"]["swegym"]["gains"]["25"]["line"]
    first_span = v["live"]["swegym"]["fractions"]["25"]["dep-span (online)"]["auc"]
    return ("- LIVE streaming (early warning): can a method separate failing from resolved runs before the trace is "
            "complete? On SWE-Gym at 25%, the dependency-structure block minus the flat size-and-counts baseline is "
            f"{line['diff']:+.3f} ROC-AUC (95% CI [{f3(line['ci_low'])}, {f3(line['ci_high'])}], paired cluster "
            "bootstrap on the first-k folds). The 20 SWE-Gym method-prefix cells read against the 0.70 early-warning "
            "bar are exploratory. At 25%, 50%, 75%, and 100%, "
            f"full displays {four('swegym', 'full')}; auditable displays {four('swegym', 'auditable (size+deps)')}; "
            f"ECOD displays {four('swegym', 'pyod (ECOD)')}; size displays {four('swegym', 'size (flat)')}; "
            f"dep-span displays {four('swegym', 'dep-span (online)')}. Random is a label-independent reference. On "
            "tau-bench, all five nonrandom entrants display ROC-AUC below 0.70 at 25%, 50%, 75%, and 100%; at 100%, "
            f"full displays {f3(tau['full'])}, auditable {f3(tau['auditable (size+deps)'])}, size "
            f"{f3(tau['size (flat)'])}, ECOD {f3(tau['pyod (ECOD)'])}, and dep-span {f3(tau['dep-span (online)'])}. "
            f"The strict per-run dependency-span scalar displays {first_span:.2f} at the first SWE-Gym prefix and is "
            "length-confounded. The 100% column is the POST-style detection check on the LIVE-filtered population; "
            "the current SWE-Gym and tau-bench LIVE and POST populations coincide rather than doing so by "
            "construction. See live_breakdown below.")


def board_text(v: dict | None = None, golden: str | None = None, seeds: dict | None = None) -> str:
    """The golden board with the first-k values in the places the manuscript's figure scripts read them: the two
    POST detection blocks, the prefix_auc means of the two live_streaming blocks, the two LIVE early-warning
    tables, and the three Reading lines that quote them."""
    v = v or values()
    golden = golden or golden_board()
    seeds = seeds or seed_record()
    lines = golden.splitlines()
    out, i, live_tables, live_blocks = [], 0, 0, 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"\[POST\] post_detection :: (swegym|tau)", line)
        if m:
            corpus = m.group(1)
            out += [line, lines[i + 1]]
            j = i + 2
            while j < len(lines) and lines[j].strip():
                name = re.match(r"\s+(.+?)\s{2,}[0-9.]+\s*$", lines[j]).group(1)
                out.append(re.sub(r"[0-9.]+\s*$", f3(v["post"][corpus]["entrants"][name]["auc"]), lines[j]))
                j += 1
            i = j
            continue
        m = re.match(r"\[LIVE\] live_streaming :: (swegym|tau)", line)
        if m:
            corpus = m.group(1)
            out += [line, lines[i + 1]]
            j = i + 2
            while j < len(lines) and lines[j].strip():
                name = re.match(r"\s+(.+?)\s{2,}[0-9.]+\s*$", lines[j]).group(1)
                cells = _live_cells(v, corpus, name)
                out.append(re.sub(r"[0-9.]+\s*$", f3(sum(cells) / len(cells)), lines[j]))
                j += 1
            live_blocks += 1
            i = j
            continue
        if line.startswith("LIVE streaming early-warning"):
            corpus = ("swegym", "tau")[live_tables]
            live_tables += 1
            out += [line, lines[i + 1]]
            j = i + 2
            while j < len(lines) and lines[j].strip():
                name = re.match(r"\s+(.+?)\s{2,}[0-9.]+\s", lines[j]).group(1)
                cells = _live_cells(v, corpus, name)
                t2d = next((f"{f}%" for f, x in zip(FRACS, cells) if x >= 0.70), ">100%")
                out.append(f"  {name:24s}" + "".join(f"{x:>8.3f}" for x in cells) + f"{t2d:>8s}")
                j += 1
            i = j
            continue
        if line.startswith("- Detection (SWE-Gym, tau-bench)"):
            line = reading_detection(v)
        elif line.startswith("- Unsupervised AD arena"):
            line = reading_arena(v, seeds)
        elif line.startswith("- LIVE streaming (early warning)"):
            line = reading_live(v)
        out.append(line)
        i += 1
    if live_tables != 2 or live_blocks != 2:
        raise SystemExit(f"the golden board has {live_blocks} live_streaming blocks and {live_tables} LIVE tables, "
                         "expected two of each")
    return "\n".join(out) + ("\n" if golden.endswith("\n") else "")


# ---------------------------------------------------------------------------------------------------
# Table 2
# ---------------------------------------------------------------------------------------------------

def e1_field(corpus: str) -> tuple[float, float, float, int]:
    """Floor, low, and high of the seven-prefix means of the field readers, and the run count at k = 4."""
    rec = e1_live()
    cells = rec["corpora"][corpus]
    means = [sum(a) / len(a) for r, a in cells["auc"].items() if r in rec["field_readers"]]
    return float(rec["floor"]), min(means), max(means), int(cells["n_runs_at_k4"])


def table2_rows(board: str | None = None) -> list[str]:
    """The six content rows of Table 2: PRE, the two LIVE rows of the E1 definition, and the three POST rows."""
    preamble, blocks = EB.read_board(board if board is not None else board_text())
    rows = []
    for spec in EB._BOARDS:
        if spec.get("gold"):
            continue  # the Gold rows moved to tab:gold-boards
        if spec["state"] == "LIVE":
            corpus = "swegym" if spec["header"].endswith("swegym") else "tau"
            floor, low, high, n = e1_field(corpus)
            name, size, unit = EB.corpus_cells(preamble, spec)
            if size != EB._thousands(str(n)):
                raise SystemExit(f"{spec['header']}: the board counts {size} runs and the E1 record {n} at k = 4")
        else:
            rws = blocks.get(spec["header"])
            if rws is None:
                raise SystemExit("board has no block %r" % spec["header"])
            floor, low, high = EB.spread(rws, spec)
            if "post_localization" in spec["header"]:
                # The board's sixteen judges include five read from data/llm_judge_addendum
                # (tools/merge_judge_board.py); widen the spread to the merged board.
                merged = json.loads((ROOT / "data" / "llm_judge_addendum" / "whoandwhen_board.json")
                                    .read_text(encoding="utf-8"))
                top1 = [arm["top1"] for arm in merged["board"]]
                low, high = min(low, min(top1)), max(high, max(top1))
            name, size, unit = EB.corpus_cells(preamble, spec)
        rows.append("%s & %s & %s & %s & %s & %.3f & %.3f--%.3f \\\\"
                    % (spec["name"], name, size, unit, spec["metric_label"], floor, low, high))
    return rows


# ---------------------------------------------------------------------------------------------------
# the statistical record and the 41-row table
# ---------------------------------------------------------------------------------------------------

FIRSTK_SCHEMA_VERSION = "1.1.0-firstk"
FIRSTK_FAMILY_DESCRIPTIONS = {  # the earlier descriptions name a two-sided test, which a first-k family does not run
    "live_swegym_threshold_auc": "Exploratory: twenty nonrandom SWE-Gym method-prefix cells against 0.70.",
    "live_tau_threshold_auc": "Twenty nonrandom tau-bench method-prefix cells against 0.70.",
}
EARLIER_TEST_FIELDS = ("verdict", "one_line_verdict", "matches_stated_claim", "expected_verdict", "direction",
                       "crosscheck", "clustered_interval", "reproduction_diagnostic")


def _sampling_units(corpus: str, n: int) -> dict:
    """The resampled population of a first-k interval: runs on SWE-Gym, task clusters of runs on tau-bench."""
    units = {"axis": AXIS[corpus], "n_runs": n}
    if corpus == "tau":
        folds = json.loads((DATA / "folds.json").read_text(encoding="utf-8"))["corpora"]["tau"]
        units["n_clusters"] = len(set(folds["group"]))
    return units


def firstk_json_schema() -> dict:
    """JSON Schema of the first-k record: the ordering-claim audit schema of tools/statistical_tests.py, except
    that a claim with firstk=true holds an estimate and an interval, a null test, and no field of the earlier test,
    and a family of first-k claims has no multiplicity correction."""
    import statistical_tests

    schema = copy.deepcopy(statistical_tests.JSON_SCHEMA)
    schema["$id"] = "https://catchbench.example/statistical-tests-firstk.schema.json"
    schema["title"] = "CatchBench ordering-claim audit, first-k record"
    schema["required"] = [*schema["required"], "firstk_note"]
    props = schema["properties"]
    props["schema_version"] = {"const": FIRSTK_SCHEMA_VERSION}
    props["firstk_note"] = {"type": "string"}
    correction = props["comparison_families"]["items"]["properties"]["correction"]
    props["comparison_families"]["items"]["properties"]["correction"] = {"enum": [correction["const"], None]}
    earlier = props["claims"]["items"]
    firstk = {
        "type": "object",
        "required": ["id", "family", "label", "metric", "estimate", "interval", "test", "variance_axes", "firstk"],
        "properties": {**{k: v for k, v in earlier["properties"].items() if k not in EARLIER_TEST_FIELDS},
                       "test": {"type": "null"}, "firstk": {"const": True}},
        "not": {"anyOf": [{"required": [k]} for k in EARLIER_TEST_FIELDS]},
    }
    props["claims"]["items"] = {"if": {"required": ["firstk"]}, "then": firstk, "else": earlier}
    return schema


def _drop_test(claim: dict) -> None:
    """A first-k claim carries an estimate and an interval and no test, so it keeps no verdict either: the earlier
    record's expected and observed verdicts, Holm p, bootstrap cross-check, clustered interval, and reproduction
    diagnostic belong to another estimand."""
    claim["test"] = None
    claim["firstk"] = True
    for key in EARLIER_TEST_FIELDS:
        claim.pop(key, None)


def _claim_update(claim: dict, a: float, b: float, d: dict, corpus: str, both: bool, n: int) -> None:
    claim["estimate"]["a"] = a
    claim["estimate"]["b"] = b
    claim["estimate"]["difference_a_minus_b"] = d["diff"]
    claim["interval"] = {"axis": AXIS_BOTH if both else AXIS[corpus],
                         "high": d["ci_high"], "level": 0.95, "low": d["ci_low"], "method": METHOD_FIRSTK}
    claim["variance_axes"] = {"run_sampling": {**_sampling_units(corpus, n),
                                               "statistic": "10,000 paired cluster-bootstrap draws on the first-k folds"},
                              "board_point_estimates": {"a": a, "b": b, "difference": d["diff"],
                                                        "axis": "first-k within-fold AUC"}}
    _drop_test(claim)


def stats_record(v: dict | None = None) -> dict:
    """tools/statistical_tests_results.json with its 58 POST and LIVE claims replaced by their first-k estimates
    and intervals."""
    v = v or values()
    new = copy.deepcopy(ES.load())
    by_id = {c["id"]: c for c in new["claims"]}
    for cid, r in v["claims"].items():
        corpus = "tau" if cid.startswith("det.tau") else "swegym"
        _claim_update(by_id[cid], r["a"], r["b"], r, corpus, r["family"] == "post_detection_auc",
                      v["post"][corpus]["n"])
    for corpus, short in (("swegym", "swe"), ("tau", "tau")):
        g, fr = v["live"][corpus]["gains"], v["live"][corpus]["fractions"]
        for f in FRACS:
            cid = f"live.{short}.{f}.auditable.vs.ecod"
            if cid in by_id:
                _claim_update(by_id[cid], fr[f]["auditable (size+deps)"]["auc"], fr[f]["pyod (ECOD)"]["auc"],
                              g[f]["claims"]["auditable_vs_ecod"], corpus, False, v["post"][corpus]["n"])
            for method in ("size (flat)", "auditable (size+deps)", "full", "pyod (ECOD)", "dep-span (online)"):
                c = by_id.get(f"live.{short}.bar.{f}.{method}")
                if c is None:
                    continue
                cell = fr[f][method]
                c["estimate"]["a"] = cell["auc"]
                c["estimate"]["difference_a_minus_b"] = cell["auc"] - 0.70
                c["interval"] = {"axis": AXIS[corpus], "high": cell["ci_high"] - 0.70, "level": 0.95,
                                 "low": cell["ci_low"] - 0.70, "method": METHOD_FIRSTK_BAR}
                c["variance_axes"] = {"run_sampling": {**_sampling_units(corpus, v["post"][corpus]["n"]),
                                                       "statistic": "first-k cluster bootstrap"},
                                      "board_point_estimate": {"axis": "first-k within-fold AUC", "value": cell["auc"]}}
                _drop_test(c)
    new["stated_claim_mismatches"] = [c["id"] for c in new["claims"]
                                      if "matches_stated_claim" in c and not c["matches_stated_claim"]]
    for family in new["comparison_families"]:
        if all(by_id[cid].get("firstk") for cid in family["claim_ids"]):
            family["correction"] = None  # its claims carry intervals and no test, so nothing is corrected
    # every tau-bench claim here is a first-k claim, so the earlier record's task-clustering settings describe none;
    # the Holm and clustered-endpoint audit entries and the splice note describe the earlier record's tests
    del new["settings"]["tau_task_clustering"]
    del new["swegym_board_splice"]
    new["audit_corrections"] = [entry for entry in new["audit_corrections"]
                                if entry["id"] not in ("holm_monotonicity", "clustered_endpoint_proximity")]
    for family in new["comparison_families"]:
        if family["id"] in FIRSTK_FAMILY_DESCRIPTIONS:
            family["description"] = FIRSTK_FAMILY_DESCRIPTIONS[family["id"]]
    new["settings"]["firstk"] = {"bootstrap_seed": v["meta"]["seed"], "bootstrap_replicates": v["meta"]["n_boot"],
                                 "folds_sha256": v["meta"]["folds_sha256"], "numpy": v["meta"]["numpy"]}
    # the interpreter and packages that produced the claims kept from the earlier record
    new["settings"]["earlier_claims_environment"] = {k: new["settings"].pop(k) for k in ("python", "package_versions")}
    new["schema_version"] = FIRSTK_SCHEMA_VERSION
    new["firstk_note"] = ("Fold-based families recomputed on the first-k folds (within-fold AUC; cluster "
                          "bootstrap intervals, paired for the method contrasts; settings.firstk gives the bootstrap seed). Updated claims carry firstk=true, an estimate and an "
                          "interval, and no test, expected verdict, or verdict, and their families no correction. All other claims are the earlier "
                          "record's own. Schema: python tools/emit_firstk_blocks.py --print-schema.")
    return new


def stats_json_text(v: dict | None = None) -> str:
    # not rounded: the claims kept from the earlier record keep their values (p values below 1e-9 included)
    return json.dumps(stats_record(v), indent=1) + "\n"


def subset_41(data: dict) -> dict:
    """The manuscript's hand-filtered subset: the first rows of each group it prints, in its order."""
    fams = {f["id"]: f for f in data["comparison_families"]}
    by_fam: dict = {}
    for c in data["claims"]:
        by_fam.setdefault(c["family"], []).append(c)
    out_f, out_c = [], []
    for fid, n in layout()["families"]:
        claims = by_fam[fid][:n]
        if len(claims) != n:
            raise SystemExit(f"group {fid} has {len(claims)} claims, the manuscript prints {n}")
        f = copy.deepcopy(fams[fid])
        f["size"] = n
        out_f.append(f)
        out_c.extend(claims)
    return {"comparison_families": out_f, "claims": out_c}


def all_contrasts_block(v: dict | None = None) -> str:
    """The 41-row table: ``emit_stats_table.contrasts`` on the subset, with the manuscript's caption and group
    headers (the prose of layout.json) and its one comment line."""
    lay = layout()["all_contrasts"]
    lines = ES.contrasts(subset_41(stats_record(v))).splitlines()
    out = []
    for line in lines:
        if line.startswith(r"\caption{"):
            line = lay["caption"]
        else:
            for fid, header in lay["headers"].items():
                if line.startswith(r"\multicolumn{5}{@{}p{13.6cm}@{}}{\texttt{" + fid.replace("_", r"\_") + "}"):
                    line = header
        out.append(line)
    out[0] = f"% BEGIN GENERATED tab:all-contrasts -- regenerate with: {COMMAND}"
    out.insert(1, lay["comment"])
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------------
# core contrasts, LIVE tables, detection table, Figure 2 data
# ---------------------------------------------------------------------------------------------------

def core_contrasts_block(v: dict | None = None) -> str:
    v = v or values()
    cc = v["core_contrasts"]
    ent = {c: v["post"][c]["entrants"] for c in cc}
    spec = [("swegym", "SWE-Gym", "Linear", "linear", "auditable (size+deps)", "size (flat)"),
            ("tau", "tau-bench", "Linear", "linear", "auditable (size+deps)", "size (flat)"),
            ("swegym", "SWE-Gym", "Matched spline", "matched", "size-spline + linear-deps", "size (spline)"),
            ("tau", "tau-bench", "Matched spline", "matched", "size-spline + linear-deps", "size (spline)")]
    lines = [
        f"% BEGIN GENERATED tab:core-contrasts -- regenerate with: {COMMAND}",
        "% First-k folds, within-fold AUC, paired cluster bootstrap (catchbench.firstk_metrics).",
        "% Source: data/firstk/firstk_values.json; one fixed assignment of five folds, so there are no seeds to average.",
        "% tau: unit=task_cluster; strata=domain; airline=50; retail=115; rows_per_task=4; draws=10000; "
        "percentiles=2.5,97.5; quantile=linear; RNG=PCG64; base_seed=20261128.",
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
        r"\caption{\textbf{The SWE-Gym gain from dependency features is $%+.3f$ against a size line and unresolved "
        r"against a size curve.}" % cc["swegym"]["linear"]["diff"],
        r"Linear compares the size line + dependencies with the size line; matched compares the size curve + "
        r"dependencies with the size curve.",
        r"The two linear contrasts were prespecified, and the two matched contrasts, which test the size "
        r"specification, are exploratory.",
        r"Each difference is arm A minus arm B in within-fold ROC-AUC.",
        r"Intervals are 95\% percentiles of 10{,}000 paired bootstrap draws that resample runs within class on "
        r"SWE-Gym and tasks within domain on tau-bench.}",
        r"\label{tab:core-contrasts}", r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
        r"Corpus & Specification & AUC difference & 95\% interval \\", r"\midrule"]
    for corpus, name, specification, key, a, b in spec:
        d = cc[corpus][key]
        lines.append(f"% A: out-of-fold scores of {a}; B: out-of-fold scores of {b}; labels: board order")
        lines.append(f"% {name} / {specification}: auc_a={ent[corpus][a]['auc']:.12f}; auc_b={ent[corpus][b]['auc']:.12f}; "
                     f"effect={d['diff']:+.12f}; interval=[{d['ci_low']:+.12f}, {d['ci_high']:+.12f}]; "
                     "method=paired cluster bootstrap on the five folds")
        lines.append(r"%s & %s & $%+.3f$ & $[%+.3f, %+.3f]$ \\"
                     % (name, specification.replace("Matched spline", "Matched"), d["diff"], d["ci_low"], d["ci_high"]))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "% END GENERATED tab:core-contrasts"]
    return "\n".join(lines) + "\n"


def live_stream_block(v: dict | None = None) -> str:
    v = v or values()
    names = [("random", "random"), ("size (flat)", "size (flat)"),
             ("auditable (size+deps)", r"\texttt{auditable} (size+deps)"), ("full", "full"),
             ("pyod (ECOD)", "PyOD (ECOD, unsup.)"), ("dep-span (online)", "dep-span (online)")]
    lines = [
        f"% BEGIN GENERATED tab:live-stream + tab:live-stream-tau -- regenerate with: {COMMAND}",
        "% One two-panel table, one within-fold AUC per cell, no t2d column (first-k folds).",
        r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{Across trace fractions on SWE-Gym, full, \texttt{auditable}, and ECOD have higher AUC "
        r"point estimates than size (flat), whose interval contains 0.5 at every fraction. The highest estimate "
        r"shown on tau-bench is 0.649.}",
        r"Cells give the within-fold ROC-AUC; for random, the mean of five random score vectors.",
        r"Table~\ref{tab:all-contrasts} gives four contrasts at the first SWE-Gym fraction with their intervals.}",
        r"\label{tab:live-stream}\label{tab:live-stream-tau}", r"\begin{tabular}{lcccc}", r"\toprule",
        r"Method & 25\% & 50\% & 75\% & 100\% \\", r"\midrule"]
    for corpus, panel in (("swegym", "SWE-Gym"), ("tau", "tau-bench")):
        lines.append(r"\multicolumn{5}{@{}l}{\emph{%s}} \\" % panel)
        for key, label in names:
            lines.append(f"{label} & " + " & ".join(f3(x) for x in _live_cells(v, corpus, key)) + r" \\")
        if corpus == "swegym":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "% END GENERATED tab:live-stream + tab:live-stream-tau"]
    fr = v["live"]["swegym"]["fractions"]
    for frac in FRACS:
        size = fr[frac]["size (flat)"]
        if not size["ci_low"] <= 0.5 <= size["ci_high"]:
            raise SystemExit(f"the caption says the SWE-Gym size (flat) interval contains 0.5; at {frac}% it does not")
        if not all(fr[frac][k]["auc"] > size["auc"] for k in ("full", "auditable (size+deps)", "pyod (ECOD)")):
            raise SystemExit(f"the caption says full, auditable, and ECOD lead size (flat); at {frac}% one does not")
    top = max(x for key, _ in names[1:] for x in _live_cells(v, "tau", key))
    if f3(top) != "0.649":
        raise SystemExit(f"the caption says the highest tau-bench estimate is 0.649, the record's is {f3(top)}")
    return "\n".join(lines) + "\n"


def det_block(v: dict | None = None) -> str:
    v = v or values()
    rows = [("random", "random"), ("size (flat)", "size (flat)"), ("pyod-flatten (ECOD)", "PyOD-flatten (ECOD)"),
            ("pygod (graph AD)", r"PyGOD-DOMINANT (graph AD)$^{\dagger}$"), ("guardian (recon-AE)", "GUARDIAN (recon-AE)"),
            ("auditable (size+deps)", r"\texttt{auditable} (size+deps)"), ("full", "full"),
            ("g-safeguard (sup GNN)", "G-Safeguard (sup GNN)")]
    s, t = v["post"]["swegym"]["entrants"], v["post"]["tau"]["entrants"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{\textbf{Failure-detection ROC-AUC on SWE-Gym and tau-bench for the headline methods.} "
             r"$\dagger$ marks the PyGOD row, whose cell is a single initialization seed. Entries are point "
             r"estimates; Table~\ref{tab:all-contrasts} gives intervals for the contrasts the text uses.}",
             r"\label{tab:det}", r"\begin{tabular}{lcc}", r"\toprule", r"Method & SWE-Gym & tau-bench \\", r"\midrule"]
    for key, label in rows:
        lines.append(f"{label} & {f3(s[key]['auc'])} & {f3(t[key]['auc'])} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def size_control_block(v: dict | None = None) -> str:
    """Figure 2's data: the machine comments that figure/make_live_size_control.py parses."""
    v = v or values()
    lv = v["live"]
    method = METHOD_FIRSTK
    n = {c: v["post"][c]["n"] for c in ("swegym", "tau")}
    nf = {c: v["post"][c]["n_failed"] for c in ("swegym", "tau")}
    out = [
        f"% BEGIN GENERATED tab:live-size-control -- regenerate with: {COMMAND}",
        "% Source: data/firstk/firstk_values.json (tools/firstk_values.py). Every AUC below is the within-fold "
        "ROC-AUC on the first-k folds.",
        "% Question: At each LIVE prefix, how much of the dependency increment survives once the size reference is "
        "allowed to bend: the within-fold ROC-AUC of the matched structural arm minus that of the fixed flexible "
        "size arm.",
        "% Estimand: within-fold ROC-AUC on the first-k folds of the matched structural arm minus that of the fixed "
        "flexible size arm",
        f"% Corpus swegym: swegym: {n['swegym']} runs (>=4 steps; {nf['swegym']} failed, "
        f"{n['swegym'] - nf['swegym']} resolved), streaming prefixes [25%, 50%, 75%, 100%], run-level outcome labels.",
        f"% Corpus tau: tau: {n['tau']} runs (>=4 steps; {nf['tau']} failed, {n['tau'] - nf['tau']} resolved), "
        "streaming prefixes [25%, 50%, 75%, 100%], run-level outcome labels.",
        "% Spline: degree=3; n_knots=5; knots=quantile; include_bias=False; extrapolation=constant.",
        f"% Every interval below: 95% percentile of {v['meta']['n_boot']} paired cluster-bootstrap draws on the "
        "first-k folds; conditional on the saved fits."]
    roles = {("swegym", "25"): "primary", ("swegym", "100"): "reproduction control",
             ("tau", "100"): "reproduction control"}
    for corpus in ("swegym", "tau"):
        for f in FRACS:
            role = roles.get((corpus, f), "declared cell")
            tab = lv[corpus]["fractions"][f]
            g = lv[corpus]["gains"][f]["curve"]
            out.append(f"% {corpus}.{f}: role={role}; labelled_as=first-k recomputation; "
                       f"independent_new_evidence={role != 'reproduction control'}; rng_label=catchbench.firstk_metrics.board_draws; "
                       f"base_seed={v['meta']['seed']}")
            for arm in ("size (flat)", "auditable (size+deps)", "size (spline)", "size-spline + linear-deps"):
                x = tab[arm]["auc"]
                out.append(f"% {corpus}.{f}: arm {arm}: within_fold_auc={x:.12f}")
            out.append(f"% {corpus}.{f}: D={g['diff']:.12f}; interval=[{g['ci_low']:.12f}, {g['ci_high']:.12f}]; "
                       f"method={method}; axis={AXIS[corpus]}")
    T = lv["swegym"]["T_25_minus_100_curve"]
    out.append(f"% temporal: T = D(swegym, 0.25) - D(swegym, 1.00); point={T['diff']:.12f}; "
               f"interval=[{T['ci_low']:.12f}, {T['ci_high']:.12f}]; method={method}")
    out.append("% END GENERATED tab:live-size-control")
    return "\n".join(out) + "\n"


def seeds_text() -> str:
    return json.dumps(rounded(seed_record(), 12), indent=1) + "\n"


# ---------------------------------------------------------------------------------------------------
# the registry and the check against the manuscript
# ---------------------------------------------------------------------------------------------------

def generate_all() -> dict[str, str]:
    """Every block, as text, keyed by name."""
    v = values()
    seeds = seed_record()
    board = board_text(v, seeds=seeds)
    return {
        "board": board,
        "table2": "\n".join(table2_rows(board)) + "\n",
        "stats_json": stats_json_text(v),
        "all_contrasts": all_contrasts_block(v),
        "core_contrasts": core_contrasts_block(v),
        "live_stream": live_stream_block(v),
        "det": det_block(v),
        "size_control": size_control_block(v),
        "pygod_seeds": json.dumps(rounded(seeds, 12), indent=1) + "\n",
    }


FILES = {"board": "board.txt", "table2": "table2_rows.tex", "stats_json": "statistical_tests_results.json",
         "all_contrasts": "tab_all_contrasts.tex", "core_contrasts": "tab_core_contrasts.tex",
         "live_stream": "tab_live_stream.tex", "det": "tab_det.tex", "size_control": "live_size_control_block.txt",
         "pygod_seeds": "pygod_seed_stability_results_20seeds.json"}


def _between(text: str, begin: str, end: str) -> tuple[int, list[str]]:
    """The lines from the line holding ``begin`` through the line holding ``end``, and the 1-based start line."""
    b = text.index(begin)
    e = text.index(end, b) + len(end)
    return text.count("\n", 0, b) + 1, text[b:e].replace("\r\n", "\n").splitlines()


def paper_block(name: str, paper: Path) -> tuple[str, int, list[str]]:
    """(file, 1-based first line, lines) of the manuscript's copy of a block."""
    def read(rel):
        return (paper / rel).read_text(encoding="utf-8")

    if name in ("board", "stats_json", "size_control", "pygod_seeds"):
        rel = "figure/" + FILES[name]
        return rel, 1, read(rel).replace("\r\n", "\n").splitlines()
    if name == "table2":
        text = read("03_benchmark.tex")
        rows = EB.table_body(text, r"\label{tab:boards}")
        rows = [r for r in rows if not r.startswith("Board &")]
        first = text.index(rows[0])
        return "03_benchmark.tex", text.count("\n", 0, first) + 1, rows
    appendix = read("09_appendix.tex")
    if name == "all_contrasts":
        start, lines = _between(appendix, "% BEGIN GENERATED tab:all-contrasts", "% END GENERATED tab:all-contrasts")
    elif name == "core_contrasts":
        start, lines = _between(appendix, "% BEGIN GENERATED tab:core-contrasts", "% END GENERATED tab:core-contrasts")
    elif name == "live_stream":
        start, lines = _between(appendix, "% BEGIN GENERATED tab:live-stream + tab:live-stream-tau",
                                "% END GENERATED tab:live-stream + tab:live-stream-tau")
    elif name == "det":
        label = appendix.index(r"\label{tab:det}")
        b = appendix.rfind(r"\begin{table}", 0, label)
        e = appendix.index(r"\end{table}", label) + len(r"\end{table}")
        start, lines = appendix.count("\n", 0, b) + 1, appendix[b:e].splitlines()
    else:
        raise KeyError(name)
    return "09_appendix.tex", start, lines


def check(paper: Path, only: list[str] | None = None, show: int = 12) -> int:
    """Compare every block with the manuscript's copy. Returns 1 on any difference."""
    blocks = generate_all()
    findings = 0
    for name, text in blocks.items():
        if only and name not in only:
            continue
        try:
            rel, start, theirs = paper_block(name, paper)
        except (OSError, ValueError, KeyError) as error:
            print(f"STALE {name}: cannot read the manuscript copy: {error}")
            findings += 1
            continue
        ours = text.splitlines()
        marker_pair = None
        if ours and theirs and ours[0].startswith("% BEGIN GENERATED"):
            marker_pair = (theirs[0], ours[0])
            ours, theirs, start = ours[1:], theirs[1:], start + 1
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(theirs, ours)) if a != b]
        extra = abs(len(theirs) - len(ours))
        marker_stale = bool(marker_pair and marker_pair[0] != marker_pair[1])
        if marker_stale:
            findings += 1
            print(f"STALE {name} marker: {rel}:{start - 1} carries {marker_pair[0]!r}, this tool prints {marker_pair[1]!r}")
        if not diff and not extra:
            print(f"ok    {name}: {rel}:{start} matches ({len(ours)} lines{', marker line aside' if marker_stale else ''})")
            continue
        findings += 1
        print(f"STALE {name}: {rel}:{start}, {len(diff)} line(s) differ, {extra} line(s) of length difference")
        for i, a, b in diff[:show]:
            print(f"  {rel}:{start + i}\n    manuscript: {a[:220]}\n    generated : {b[:220]}")
    print(f"\n{findings} finding(s) against the manuscript" if findings else "\nevery block matches the manuscript")
    return 1 if findings else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--print", dest="show", choices=sorted(FILES), help="print one block to stdout")
    parser.add_argument("--check", action="store_true", help="compare every block with the manuscript")
    parser.add_argument("--paper", default=os.environ.get("CATCHBENCH_PAPER_DIR"),
                        help="manuscript directory (or set CATCHBENCH_PAPER_DIR)")
    parser.add_argument("--only", nargs="+", choices=sorted(FILES), help="restrict --check to these blocks")
    parser.add_argument("--out", type=Path, default=BLOCKS_DIR, help="directory the blocks are written to")
    parser.add_argument("--recompute", action="store_true",
                        help="first refit the supervised entrants and rewrite data/firstk/firstk_values.json")
    parser.add_argument("--print-schema", action="store_true",
                        help="print the JSON Schema of the first-k statistical record and exit")
    args = parser.parse_args()
    if args.print_schema:
        print(json.dumps(firstk_json_schema(), indent=2, sort_keys=True))
        return 0
    if args.recompute:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the corpora are read from the pinned local snapshots
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.setdefault(name, "1")  # the record must not depend on the core count
        import torch  # noqa: F401  (macOS OpenMP: before numpy and scikit-learn)
        import warnings

        warnings.filterwarnings("ignore", category=RuntimeWarning)  # spurious macOS BLAS matmul flags
        import catchbench
        from catchbench import firstk

        print(f"catchbench from {Path(catchbench.__file__).resolve()}", flush=True)

        firstk.write_values(firstk.compute_values())
        print("rewrote", firstk.values_path())
    if args.check:
        if not args.paper:
            parser.error("--check needs --paper <dir> or CATCHBENCH_PAPER_DIR")
        return check(Path(args.paper), args.only)
    blocks = generate_all()
    if args.show:
        sys.stdout.write(blocks[args.show])
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in blocks.items():
        (args.out / FILES[name]).write_text(text, encoding="utf-8", newline="\n")
        print("wrote", args.out / FILES[name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
