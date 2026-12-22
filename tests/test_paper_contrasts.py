"""Check the values and paired intervals behind the KDD comparison tables."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper import budget, hashmatch, paired
from paper.pre_checks import public_pre


def _interval(cell):
    return [cell.get("point", cell.get("diff", cell.get("point_diff"))),
            cell["ci_low"], cell["ci_high"]]


def _cells(primary, exact, alerts, public):
    for judge in budget.FRONTIER_JUDGES:
        row = exact["judges"][judge]
        for v in ("C2", "k4", "post"):
            yield primary["readers"][judge + ":" + v]["balanced_12"]["estimate"]
            yield row["views"][v]["point"]
        for v in ("C2", "k4"):
            yield from _interval(primary["diffs"]["balanced_12"][f"{judge}:post - {judge}:{v}"])
            yield from _interval(row["paired_diffs"]["post_minus_" + v])
        yield from _interval(row["views"]["agent_rate"])
        yield from _interval(row["paired_diffs"]["post_minus_agent_rate"])
        for corpus in ("swegym", "taubench"):
            for mode in ("C2", "LIVE", "POST"):
                for key in ("0.01", "0.02", "0.05", "0.1", "0.2"):
                    cell = alerts["sweep"][corpus][mode][judge][key]
                    yield cell["tpr"]
                    yield cell["fpr"]
        boot = alerts["bootstrap"]["corpora"]["swegym"]
        yield from _interval(boot["budget_contrasts"]["POST"][judge]["0.1-0.05"]["tpr"])
        tie = boot["post_tie_cis"][judge]["0.05"]["contrasts"]["tie_mass_rand_minus_cons"]
        yield from _interval(tie["tpr"])
    for scope in ("crewai", "mcp", "natural"):
        contrast = public["paired_bootstrap_contrasts"]["primary"][scope][
            public_pre.JUDGE_METHOD + "_minus_declaration_order"]
        for label in contrast["metrics"]:
            if label == "micro_f1" or scope == "natural":
                cell = contrast["metrics"][label]
                yield cell["a_point"]
                yield cell["b_point"]
                yield from _interval(cell)


def test_default_comparison_tables():
    expected = json.loads(Path(__file__).with_name("paper_contrasts.json").read_text())
    cells = _cells(paired.build(include_prefixes=False)["primary"],
                   hashmatch.build_report()["subsets"]["exact_request_sha"],
                   budget.build(), public_pre.run_analysis())
    assert list(cells) == pytest.approx(expected, abs=1e-5)
