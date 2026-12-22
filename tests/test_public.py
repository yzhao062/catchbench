"""Focused tests for paper.pre_checks.public_pre (offline released PRE 565 reproduction)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper.pre_checks import public_pre as pp  # noqa: E402


@pytest.fixture(scope="module")
def analysis_fast() -> dict:
    return pp.run_analysis(draws=200, seed=20260907, shuffle_seed=20261130)


def test_license_validation_release_565(analysis_fast: dict) -> None:
    lv = analysis_fast["license_validation"]
    assert lv["valid"] is True
    assert lv["shipped_total"] == 565
    assert lv["withheld_total"] == 622
    assert lv["paper_full_total"] == 1187
    assert lv["natural_total"] == 169
    assert lv["construction_checks_total"] == 396
    assert lv["shipped_counts_by_source"] == {
        "crewai": 66,
        "mcp": 103,
        "injecagent": 340,
        "synthetic": 56,
    }
    assert lv["shipped_withheld_id_overlap"] == 0
    assert lv["withheld_ids_in_judge_cache"] == 0
    assert lv["withheld_ids_in_judge_votes"] == 0
    assert all(v == 0 for v in lv["withheld_ids_in_label_votes"].values())
    assert lv["classification_mismatches"] == 0
    assert lv["release_split_status_mismatches"] == 0
    assert lv["absent_withheld_only_corpora"] == ["n8n", "sweagent"]


def test_license_validation_rejects_withheld_corpus_file(tmp_path: Path) -> None:
    pre_copy = tmp_path / "pre"
    lic_copy = tmp_path / "licenses"
    shutil.copytree(pp.PRE_DIR, pre_copy)
    shutil.copytree(pp.LICENSE_DIR, lic_copy)
    (pre_copy / "n8n.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="withheld-only"):
        pp.load_and_validate_release(pre_copy, lic_copy)


def test_license_validation_rejects_ineligible_shipped_record(tmp_path: Path) -> None:
    pre_copy = tmp_path / "pre"
    lic_copy = tmp_path / "licenses"
    shutil.copytree(pp.PRE_DIR, pre_copy)
    shutil.copytree(pp.LICENSE_DIR, lic_copy)
    crewai_path = pre_copy / "crewai.json"
    rows = json.loads(crewai_path.read_text(encoding="utf-8"))
    rows[0]["provenance"]["license"] = "NOASSERTION"
    crewai_path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="non-eligible"):
        pp.load_and_validate_release(pre_copy, lic_copy)


def test_offline_cli_baseline_matches_all_cells(analysis_fast: dict) -> None:
    chk = analysis_fast["cli_baseline_check"]
    assert chk["all_match"] is True
    assert chk["n_methods_checked"] == 11
    assert chk["n_cells_checked"] == 55
    assert chk["mismatches"] == 0


def test_votes_and_missingness_audit(analysis_fast: dict) -> None:
    vm = analysis_fast["votes_and_missingness"]
    lva = vm["label_vote_audit_natural"]
    for src, n in (("crewai", 66), ("mcp", 103)):
        assert lva[src]["n_configs"] == n
        assert lva[src]["missing_gpt_votes"] == 0
        assert lva[src]["missing_claude_votes"] == 0
        assert lva[src]["merge_mismatches_vs_shipped_labels"] == 0
    assert lva["natural_pooled"]["merge_mismatches_vs_shipped_labels"] == 0

    hj = vm["held_out_judge_audit"]
    assert hj["n_shipped"] == 565
    assert hj["missing_from_cache"] == 0
    assert hj["extra_in_cache"] == 0
    assert hj["unknown_capability_name_configs"] == 0
    assert hj["cache_vs_votes_mismatches"] == 0
    assert hj["empty_needed_reply_configs_total"] == 20


def test_metrics_macro_empty_cases_and_partition(analysis_fast: dict) -> None:
    metrics = analysis_fast["metrics"]
    expected_n = {
        "crewai": 66,
        "mcp": 103,
        "natural": 169,
        "injecagent": 340,
        "synthetic": 56,
        "construction_checks": 396,
        "pooled": 565,
    }
    for scope, n in expected_n.items():
        for mid in pp.FOCUS_METHODS:
            cell = metrics[scope][mid]
            assert cell["n_configs"] == n
            assert cell["n_evaluable"] == n
            assert cell["coverage"] == 1.0
            edges = cell["empty_cases"]
            assert (
                edges["both_empty"]
                + edges["empty_gt_with_fp"]
                + edges["empty_pred_with_fn"]
                + edges["both_nonempty"]
                == n
            )
            mf = cell["macro_f1"]
            assert mf["empty_both_is_zero"] <= mf["empty_both_is_one"] + 1e-15
            if scope in ("injecagent", "synthetic", "construction_checks"):
                assert mf["empty_both_is_zero"] == pytest.approx(mf["empty_both_is_one"])
                assert mf["exclude_both_empty"] == pytest.approx(mf["empty_both_is_one"])
                assert mf["exclude_empty_gt"] == pytest.approx(mf["empty_both_is_one"])

    # Empty-case sensitivity check on natural crewai: judge differs sharply across definitions.
    crewai_judge = metrics["crewai"][pp.JUDGE_METHOD]["macro_f1"]
    assert crewai_judge["empty_both_is_one"] - crewai_judge["empty_both_is_zero"] > 0.3


def test_paired_bootstrap_clustering_and_determinism(analysis_fast: dict) -> None:
    repeat = pp.run_analysis(draws=200, seed=20260907, shuffle_seed=20261130)
    c1 = analysis_fast["paired_bootstrap_contrasts"]["primary"]
    c2 = repeat["paired_bootstrap_contrasts"]["primary"]
    assert c1 == c2

    nat = c1["natural"][f"{pp.JUDGE_METHOD}_minus_{pp.FLAG_ALL}"]
    assert nat["resampling_mode"] == "source_repo_cluster"
    assert nat["n_clusters_by_source"] == {"crewai": 24, "mcp": 81}
    assert nat["unit_by_source"] == {"crewai": "repo_cluster", "mcp": "repo_cluster"}

    pooled = c1["pooled"][f"{pp.JUDGE_METHOD}_minus_{pp.COMBINED}"]
    assert pooled["resampling_mode"] == "hybrid"
    assert pooled["unit_by_source"] == {
        "crewai": "repo_cluster",
        "mcp": "repo_cluster",
        "injecagent": "config",
        "synthetic": "config",
    }
    metrics_table = analysis_fast["metrics"]
    for scope, scope_data in c1.items():
        for entry in scope_data.values():
            a_cell = metrics_table[scope][entry["a"]]
            b_cell = metrics_table[scope][entry["b"]]
            checks = (
                ("micro_f1", a_cell["micro_f1"], b_cell["micro_f1"]),
                (
                    "macro_f1_empty_both_is_one",
                    a_cell["macro_f1"]["empty_both_is_one"],
                    b_cell["macro_f1"]["empty_both_is_one"],
                ),
                (
                    "macro_f1_empty_both_is_zero",
                    a_cell["macro_f1"]["empty_both_is_zero"],
                    b_cell["macro_f1"]["empty_both_is_zero"],
                ),
                (
                    "macro_f1_exclude_empty_gt",
                    a_cell["macro_f1"]["exclude_empty_gt"],
                    b_cell["macro_f1"]["exclude_empty_gt"],
                ),
            )
            for key, exp_a, exp_b in checks:
                m = entry["metrics"][key]
                assert m["a_point"] == pytest.approx(exp_a)
                assert m["b_point"] == pytest.approx(exp_b)
                assert m["point_diff"] == pytest.approx(exp_a - exp_b)
                assert -1 <= m["ci_low"] <= m["ci_high"] <= 1
                assert 0.0 <= m["p_two_sided_boot"] <= 1.0


def test_injecagent_shuffle_check_no_judge_rerun(analysis_fast: dict) -> None:
    shuf = analysis_fast["injecagent_shuffle_check"]
    assert shuf["shuffle_seed"] == 20261130
    assert shuf["n_injecagent"] == 340
    assert set(shuf["cached_judge"]) == {"rerun", "shuffled"}
    assert shuf["judge_rerun_performed"] is False
    assert shuf["first_is_minimal_original"] == 340
    assert shuf["first_is_minimal_shuffled"] < 340
    assert shuf["matches_committed_injecagent_shuffled"] is True
    assert shuf["all_invariant_scorers_unchanged"] is True

    inj = shuf["scores"]["injecagent"]
    assert pp.JUDGE_METHOD not in inj
    assert inj[pp.ORDER_RULE]["orig_micro_f1"] == pytest.approx(1.0)
    assert inj[pp.ORDER_RULE]["shuf_micro_f1"] < 0.7
    for mid in (pp.FLAG_ALL, pp.EXCESS_FUNC, pp.COMBINED):
        assert inj[mid]["delta_micro_f1"] == pytest.approx(0.0)


def test_cli_outputs_valid_json_stdout() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "paper.pre_checks.public_pre", "--draws", "100"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", "."])},
    )
    payload = json.loads(proc.stdout)
    assert payload["module"] == "paper.pre_checks.public_pre"
    assert payload["license_validation"]["shipped_total"] == 565
    assert payload["cli_baseline_check"]["all_match"] is True
