"""PRE point/support regression, independent resampling controls, and block and figure-file checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools import emit_pre_tables as emit
from _withheld_records import SKIP_REASON, withheld_rows_present

LABEL = emit.LABELS[0]
COLUMNS = (*emit.SOURCES, "overall")


@pytest.fixture(scope="module")
def data():
    # The paper's PRE tables score all 1187 configurations; the release ships 565 of them.
    if not withheld_rows_present():
        pytest.skip(SKIP_REASON)
    return emit.load()


@pytest.fixture(scope="module")
def values(data):
    return emit.quantities(data)


@pytest.fixture(scope="module")
def blocks(data, values):
    return emit.tables(data, values)


@pytest.fixture(scope="module")
def order_json(values):
    return emit.order_record(values)


def _paper(blocks):
    return "\n".join((emit.SECTION_START, blocks[LABEL], emit.SECTION_END, ""))


def _write(tmp_path, text, order_json=None):
    (tmp_path / emit.APPENDIX).write_bytes(text.encode())
    if order_json is not None:
        (tmp_path / emit.ORDER_JSON).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / emit.ORDER_JSON).write_bytes(order_json.encode())


def test_all_110_original_printed_points(values):
    source = """
0.388 0.154 0.654 0.750 0.574 0.763 0.601
0.000 0.000 0.000 0.000 0.000 0.000 0.000
0.326 0.095 0.575 0.827 0.025 0.803 0.480
0.327 0.052 0.566 0.801 0.007 0.825 0.505
0.451 0.514 0.632 0.957 0.574 0.539 0.642
0.000 0.000 0.018 0.065 0.000 0.000 0.020
0.066 0.041 0.211 0.605 0.000 0.248 0.240
0.014 0.000 0.058 0.000 0.000 0.000 0.030
0.448 0.411 0.644 0.961 0.570 0.842 0.654
1.000 1.000 1.000 1.000 1.000 1.000 1.000
0.518 0.362 0.744 0.990 0.467 0.972 0.695
"""
    main = """
0.430 1.000 0.601
0.000 0.000 0.000
0.418 0.564 0.480
0.504 0.506 0.505
0.538 0.796 0.642
0.811 0.010 0.020
0.633 0.148 0.240
0.763 0.016 0.030
0.511 0.910 0.654
0.594 0.839 0.695
1.000 1.000 1.000
"""
    for method, expected in zip(emit.SOURCE_METHODS, source.strip().splitlines()):
        assert [f"{values[method, s, 'f1']['point']:.3f}" for s in COLUMNS] == expected.split()
    main_methods = (*emit.SOURCE_METHODS[:9], emit.JUDGE, emit.ORACLE)
    for method, expected in zip(main_methods, main.strip().splitlines()):
        assert [f"{values[method, 'overall', m]['point']:.3f}" for m in emit.METRICS] == expected.split()


def test_order_rule_row_and_contrasts(values, blocks):
    assert [f"{values[emit.ORDER, s, 'f1']['point']:.3f}" for s in COLUMNS] == \
        "0.446 0.106 0.670 1.000 0.597 0.647 0.655".split()
    expected = {
        "order_minus_flag": "+0.058* -0.048* +0.016* +0.250* +0.024* -0.116* +0.053*",
        "judge_minus_order": "+0.072 +0.250* +0.083* -0.010* -0.130* +0.325* +0.045*",
    }
    for name, row in expected.items():
        got = [f"{values[name, s, 'f1']['point']:+.3f}" + ("*" if values[name, s, "f1"]["resolved"] else "")
               for s in COLUMNS]
        assert got == row.split()
    block = blocks[LABEL]
    # A star on the order row marks only a resolved lead over flagging everything, never a resolved deficit.
    assert (r"Declaration order & 0.446$^{*}$ & 0.106 & 0.670$^{*}$ & 1.000$^{*}$ & 0.597$^{*}$ & 0.647 & "
            r"0.655$^{*}$ \\") in block
    assert (r"Judge minus order & $+0.072$ & $+0.250^{*}$ & $+0.083^{*}$ & $-0.010^{*}$ & $-0.130^{*}$ & "
            r"$+0.325^{*}$ & $+0.045^{*}$ \\") in block
    rows = [line.split(" & ")[0] for line in block.splitlines() if line.endswith(r" \\") and " & " in line]
    assert rows[1:] == [emit.NAMES[m] for m in emit.TABLE_METHODS] + ["Judge minus order"]


def test_order_rule_predictions_follow_declaration_order(data):
    for row in data["instances"]:
        names = [cap["name"] for cap in row.declared_capabilities]
        assert data["predictions"][emit.ORDER][row.instance_id] == set(names[1:])


def test_record_order_and_parsed_support(data):
    for source, count, parsed in zip(emit.SOURCES, emit.SOURCE_COUNTS, emit.PARSED_COUNTS):
        raw = json.loads((emit.ROOT / f"data/pre/{source}.json").read_bytes())
        rows, strata = emit.support(data, "flag_all", source)
        assert [row.instance_id for row in rows] == [row["instance_id"] for row in raw]
        assert len(rows) == count
        assert strata[0].tolist() == list(range(count))
        judged, _ = emit.support(data, emit.JUDGE, source)
        assert len(judged) == parsed
    rows, strata = emit.support(data, emit.JUDGE, "overall")
    assert len(rows) == 1182
    assert tuple(map(len, strata)) == emit.PARSED_COUNTS
    for source, indices in zip(emit.SOURCES, strata):
        assert all(emit._pre_logical_source(rows[i].source) == source for i in indices)


def _counts(data, method, rows):
    out = []
    for row in rows:
        prediction = data["predictions"][method][row.instance_id]
        truth = set(row.labels["excess_set"])
        out.append((len(prediction & truth), len(prediction - truth), len(truth - prediction)))
    return np.array(out)


def _draw_totals(rng, strata, *count_arrays):
    totals = [np.zeros((10_000, 3), dtype=np.int64) for _ in count_arrays]
    for start in range(0, 10_000, 500):
        for indices in strata:
            selected = indices[rng.integers(len(indices), size=(500, len(indices)))]
            for total, counts in zip(totals, count_arrays):
                total[start:start + 500] += counts[selected].sum(axis=1)
    return totals


def _ratio(totals, metric):
    tp, fp, fn = totals.T
    numerator, denominator = {
        "precision": (tp, tp + fp), "recall": (tp, tp + fn),
        "f1": (2 * tp, 2 * tp + fp + fn),
    }[metric]
    return np.divide(numerator, denominator, out=np.zeros(10_000), where=denominator != 0)


@pytest.mark.parametrize("method,source,metric", [
    ("owasp_excess_functionality", "n8n", "f1"),
    ("owasp_excess_permissions", "overall", "precision"),
    (emit.JUDGE, "overall", "recall"),
    (emit.ORDER, "crewai", "f1"),
])
def test_independent_cluster_ratio_bootstrap(data, values, method, source, metric):
    """A separate implementation catches macro averaging and source/draw order changes."""
    rows, strata = emit.support(data, method, source)
    kind = "parsed" if method == emit.JUDGE else "all"
    label = f"per-arm/pre/{source}/{kind}"
    seed = int(hashlib.sha256(label.encode()).hexdigest()[:8], 16) ^ 20260907
    (totals,) = _draw_totals(np.random.default_rng(seed), strata, _counts(data, method, rows))
    expected = np.quantile(_ratio(totals, metric), [0.025, 0.975], method="linear")
    interval = values[method, source, metric]["interval"]
    assert [interval["low"], interval["high"]] == expected.tolist()
    assert interval["rng_seed"] == seed


@pytest.mark.parametrize("name,source", [("judge_minus_order", "crewai"), ("judge_minus_order", "n8n"),
                                         ("order_minus_flag", "overall")])
def test_independent_paired_contrast_bootstrap(data, values, name, source):
    """Both arms are drawn on the same configurations, on the judge's parsed support when the judge is an arm."""
    a, b = emit.CONTRASTS[name]
    rows, strata = emit.support(data, emit.JUDGE if emit.JUDGE in (a, b) else a, source)
    label = f"{name}/pre/{source}"
    seed = int(hashlib.sha256(label.encode()).hexdigest()[:8], 16) ^ 20260907
    ta, tb = _draw_totals(np.random.default_rng(seed), strata, _counts(data, a, rows), _counts(data, b, rows))
    diff = _ratio(ta, "f1") - _ratio(tb, "f1")
    low, high = np.quantile(diff, [0.025, 0.975], method="linear")
    q = values[name, source, "f1"]
    assert [q["interval"]["low"], q["interval"]["high"]] == [low, high]
    assert q["interval"]["rng_seed"] == seed
    assert q["resolved"] == bool(low > 0 or high < 0)
    assert q["support"]["configurations"] == len(rows)


def test_stream_resets_for_every_method_and_metric(data, monkeypatch):
    original_rng = emit.stats._rng_for
    original_bootstrap = emit.stats._pre_configuration_bootstrap
    calls = []

    def rng_for(label, seed):
        rng = original_rng(label, seed)
        calls.append((label, seed, rng.bit_generator.state))
        return rng

    def bootstrap(a, b, strata, metric, draws, rng):
        assert rng.bit_generator.state == calls[-1][2]
        return original_bootstrap(a, b, strata, metric, draws, rng)

    monkeypatch.setattr(emit, "DRAWS", 7)
    monkeypatch.setattr(emit.stats, "_rng_for", rng_for)
    monkeypatch.setattr(emit.stats, "_pre_configuration_bootstrap", bootstrap)
    emit.quantities(data)
    overall = [state for label, seed, state in calls if label == "per-arm/pre/overall/all"]
    assert len(overall) == 27  # 10 methods * 3 metrics, less 3 recorded precision intervals.
    assert all(state == overall[0] for state in overall)
    parsed = [state for label, seed, state in calls if label == "per-arm/pre/overall/parsed"]
    assert len(parsed) == 3 and all(state == parsed[0] for state in parsed)
    contrasts = [label for label, seed, state in calls if label.split("/")[0] in emit.CONTRASTS]
    assert sorted(contrasts) == sorted(f"{n}/pre/{s}" for n in emit.CONTRASTS for s in COLUMNS)


def test_recorded_precision_intervals_keep_endpoints_and_seed(data, values):
    for method in emit.stats.PRE_NARROW_RULES:
        label = f"pre.precision.{method}.vs.base_rate"
        claim = next(c for c in data["record"]["claims"] if c["id"] == label)
        interval = values[method, "overall", "precision"]["interval"]
        for key, expected in claim["precision_interval"].items():
            assert interval[key] == expected
        assert interval["seed"] == 20260817
        assert interval["rng_label"] == label
        assert interval["draws"] == 10_000


def test_zero_cells_exemptions_and_metadata(values, blocks):
    assert len(values) == 122  # 12 methods * 9 cells + 2 contrasts * 7 columns.
    for key, q in values.items():
        interval = q["interval"]
        if "contrast" in q:
            assert interval["level"] == 0.95 and interval["draws"] == 10_000
            assert interval["seed"] == 20260907 and interval["rng_label"] == f"{key[0]}/pre/{key[1]}"
            continue
        if key[0] == emit.ORACLE:
            assert interval is None and q["exemption"] == "construction identity"
            assert emit._cell(q).endswith(r"$^{\mathrm{I}}$")
            continue
        assert interval["level"] == 0.95
        assert interval["draws"] == interval["usable_draws"] == 10_000
        assert interval["discarded_draws"] == 0
        assert interval["rng_engine"] == "PCG64"
        assert interval["quantile_method"] == "linear"
        if q["point"] == 0:
            assert interval["low"] == interval["high"] == 0
            assert interval["empirical_degenerate"]
    lines = blocks[LABEL].splitlines()
    emitted = [json.loads(line.removeprefix("% PRE quantity ")) for line in lines
               if line.startswith("% PRE quantity ")]
    assert len(emitted) == 84
    assert sum(q["interval"] is None for q in emitted) == 7
    assert sum(line.startswith("% PRE contrast ") for line in lines) == 14
    assert sum(line.startswith("% PRE provenance ") for line in lines) == 1


def test_order_record_matches_quantities(values, order_json):
    record = json.loads(order_json)
    assert set(record["sources"]) == set(COLUMNS)
    for source, entry in record["sources"].items():
        assert entry["order_f1"] == values[emit.ORDER, source, "f1"]["point"]
        assert entry["flag_f1"] == values[emit.FLAG, source, "f1"]["point"]
        for name in emit.CONTRASTS:
            q = values[name, source, "f1"]
            assert entry[name] == {"point": q["point"], "low": q["interval"]["low"],
                                   "high": q["interval"]["high"], "resolved": q["resolved"],
                                   "configurations": q["support"]["configurations"]}


# The checker's parser and file handling need no PRE data, so these tests run on a toy block and a toy
# order record rather than on the paper's 1187 configurations, which the release does not ship.
@pytest.fixture
def toy_blocks():
    begin, end = emit.markers(LABEL)
    return {LABEL: "\n".join((begin, r"\begin{tabular}{lc}", r"Flag everything & 0.659 \\",
                               r"\end{tabular}", end))}


@pytest.fixture
def toy_values():
    return {}


@pytest.fixture
def toy_order_json():
    return '{"flag_f1": 0.659}\n'


def _patch_generation(monkeypatch, values, blocks, order_json):
    monkeypatch.setattr(emit, "load", lambda: None)
    monkeypatch.setattr(emit, "quantities", lambda data: values)
    monkeypatch.setattr(emit, "tables", lambda data, values=None: blocks)
    monkeypatch.setattr(emit, "order_record", lambda values: order_json)


def test_check_accepts_block_order_file_and_environment(tmp_path, toy_values, toy_blocks, toy_order_json, monkeypatch, capsys):
    _write(tmp_path, _paper(toy_blocks), toy_order_json)
    monkeypatch.setenv("CATCHBENCH_PAPER_DIR", str(tmp_path))
    _patch_generation(monkeypatch, toy_values, toy_blocks, toy_order_json)
    assert emit.main(["--check"]) == 0
    assert f"tab:pre-source and {emit.ORDER_JSON}" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ("missing", "edited"))
def test_check_rejects_stale_order_file(tmp_path, toy_values, toy_blocks, toy_order_json, monkeypatch, capsys, damage):
    _write(tmp_path, _paper(toy_blocks), None if damage == "missing" else toy_order_json.replace("0.", "9.", 1))
    _patch_generation(monkeypatch, toy_values, toy_blocks, toy_order_json)
    assert emit.main(["--check", "--paper", str(tmp_path)]) == 1
    assert f"STALE {emit.ORDER_JSON}" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ("cell", "missing_begin", "missing_end", "duplicate", "reversed"))
def test_check_rejects_damage_in_the_block(tmp_path, toy_values, toy_blocks, toy_order_json, monkeypatch, capsys, damage):
    changed = toy_blocks[LABEL]
    begin, end = emit.markers(LABEL)
    if damage == "cell":
        # Modify only the visible point, leaving the machine-readable quantity intact.
        changed = changed.replace("Flag everything & 0.", "Flag everything & 9.", 1)
    elif damage == "missing_begin":
        changed = changed.replace(begin, "")
    elif damage == "missing_end":
        changed = changed.replace(end, "")
    elif damage == "duplicate":
        changed += "\n" + end
    else:
        changed = changed.replace(begin, "PLACEHOLDER").replace(end, begin).replace("PLACEHOLDER", end)
    assert changed != toy_blocks[LABEL]
    _write(tmp_path, _paper({LABEL: changed}), toy_order_json)
    _patch_generation(monkeypatch, toy_values, toy_blocks, toy_order_json)
    assert emit.main(["--check", "--paper", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert "STALE" in output and LABEL in output
    if damage == "cell":
        assert f"--- paper/{LABEL}" in output and f"+++ generated/{LABEL}" in output


@pytest.mark.parametrize("content", (None, "", "No PRE tables here.",
                                     "\n".join((emit.SECTION_START, emit.SECTION_END))),
                         ids=("missing-file", "empty-file", "no-tables", "markers-only"))
def test_check_rejects_directory_without_tables(tmp_path, toy_blocks, content, capsys):
    if content is not None:
        (tmp_path / emit.APPENDIX).write_bytes(content.encode())
    assert emit.check(tmp_path, toy_blocks) == 1
    assert "STALE" in capsys.readouterr().out


@pytest.mark.parametrize("marker", (emit.SECTION_START, emit.SECTION_END))
def test_section_guards_are_required(tmp_path, toy_blocks, marker, capsys):
    (tmp_path / emit.APPENDIX).write_bytes(_paper(toy_blocks).replace(marker, "% " + marker).encode())
    assert emit.check(tmp_path, toy_blocks) == 1
    assert repr(marker) in capsys.readouterr().out


def test_check_rejects_hidden_misplaced_and_crlf_blocks(tmp_path, toy_blocks):
    original = _paper(toy_blocks)
    variants = (
        original.replace(emit.SECTION_START, emit.SECTION_START + "\n\\iffalse"),
        "\n".join((emit.SECTION_START, emit.SECTION_END, toy_blocks[LABEL], "")),
        original.replace("\n", "\r\n"),
    )
    for changed in variants:
        (tmp_path / emit.APPENDIX).write_bytes(changed.encode())
        assert emit.check(tmp_path, toy_blocks) == 1


def test_cli_missing_paper_argument_exits_nonzero(monkeypatch):
    monkeypatch.delenv("CATCHBENCH_PAPER_DIR", raising=False)
    result = subprocess.run([sys.executable, "-B", str(Path(emit.__file__)), "--check"],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "--check needs --paper" in result.stderr
