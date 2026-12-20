"""The first-k protocol: the fold file, the statistics, the values record, and the blocks printed from them.

Every SWE-Gym and tau-bench detection and early-warning number of the manuscript is scored on one fixed set
of five folds (``data/firstk/folds.json``) with the within-fold AUC, and every interval comes from the paired
cluster bootstrap of ``catchbench.firstk_metrics``. These tests bind the pieces to each other offline: the
committed values record to the committed fold file, the blocks of ``tools/emit_firstk_blocks.py`` to the
record, and the statistics to a brute-force computation. One test recomputes the record from the corpora and
compares it with the committed one; it skips where GRADE or the cached corpora are absent.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
DATA = ROOT / "data" / "firstk"
sys.path.insert(0, str(TOOLS))

import emit_boards_table as ebt  # noqa: E402
import emit_firstk_blocks as efb  # noqa: E402

from catchbench import firstk_metrics as fm  # noqa: E402
from catchbench import fold_injection as fi  # noqa: E402

FOLDS = json.loads((DATA / "folds.json").read_text(encoding="utf-8"))
VALUES = json.loads((DATA / "firstk_values.json").read_text(encoding="utf-8"))


# --- the fold file ---------------------------------------------------------------------------------------


def test_the_fold_file_describes_the_two_populations():
    swe, tau = FOLDS["corpora"]["swegym"], FOLDS["corpora"]["tau"]
    assert (swe["n"], swe["n_failed"]) == (376, 188)
    assert (tau["n"], tau["n_failed"]) == (660, 363)
    for entry in (swe, tau):
        n = entry["n"]
        assert len(entry["labels"]) == len(entry["fold"]) == len(entry["keys"]) == len(entry["n_steps"]) == n
        assert sum(entry["labels"]) == entry["n_failed"]
        assert sorted(set(entry["fold"])) == list(range(FOLDS["n_folds"]))
        assert entry["fold_sizes"] == [entry["fold"].count(f) for f in range(5)]
        assert len(set(entry["keys"])) == n


def test_tau_bench_attempts_at_one_task_share_a_fold_and_domains_are_stratified():
    tau = FOLDS["corpora"]["tau"]
    by_task: dict = {}
    for group, fold in zip(tau["group"], tau["fold"]):
        by_task.setdefault(group, set()).add(fold)
    assert len(by_task) == 165 and all(len(f) == 1 for f in by_task.values())
    assert all(sum(1 for g, f in by_task.items() if next(iter(f)) == k) == 33 for k in range(5))
    per_domain = {d: len({g for g, dom in zip(tau["group"], tau["domain"]) if dom == d}) for d in set(tau["domain"])}
    assert per_domain == {"airline": 50, "retail": 115}


def test_the_fold_file_is_class_balanced_on_swe_gym():
    swe = FOLDS["corpora"]["swegym"]
    assert max(swe["fold_failed"]) - min(swe["fold_failed"]) <= 1
    assert max(swe["fold_sizes"]) - min(swe["fold_sizes"]) <= 1


def test_the_fold_file_carries_no_local_path():
    text = (DATA / "folds.json").read_text(encoding="utf-8")
    assert "/Users/" not in text and "/private/" not in text and "C:\\" not in text


def test_the_installed_assignment_refuses_a_population_it_does_not_hold():
    assignment = fi.load(DATA / "folds.json")
    labels = np.asarray(FOLDS["corpora"]["swegym"]["labels"])
    assert np.array_equal(assignment.fold_ids(labels), FOLDS["corpora"]["swegym"]["fold"])
    with pytest.raises(ValueError, match="matches no exported corpus"):
        assignment.fold_ids(np.zeros(10, dtype=int))
    first_failed, first_resolved = int(np.flatnonzero(labels == 1)[0]), int(np.flatnonzero(labels == 0)[0])
    swapped = labels.copy()
    swapped[[first_failed, first_resolved]] = swapped[[first_resolved, first_failed]]  # same counts, other order
    with pytest.raises(ValueError):
        assignment.fold_ids(swapped)


def test_split_pairs_follow_the_injected_folds_and_fall_back_without_them():
    y = np.asarray(FOLDS["corpora"]["swegym"]["labels"])
    X = np.zeros((len(y), 1))
    fi.install(DATA / "folds.json")
    try:
        pairs = fi.split_pairs(X, y, seed=3)
        fold = np.asarray(FOLDS["corpora"]["swegym"]["fold"])
        assert [sorted(te.tolist()) for _, te in pairs] == [np.flatnonzero(fold == k).tolist() for k in range(5)]
        assert all(set(tr) == set(range(len(y))) - set(te) for tr, te in pairs)
    finally:
        fi.install(None)
    assert fi.active() is None
    first, second = fi.split_pairs(X, y, 1), fi.split_pairs(X, y, 2)
    assert sorted(first[0][1].tolist()) != sorted(second[0][1].tolist())  # the seed moves the earlier folds


# --- the statistics ---------------------------------------------------------------------------------------


def _brute_force_within_fold_auc(y, score, fold):
    num, den = 0.0, 0
    for i in range(len(y)):
        for j in range(len(y)):
            if y[i] == 1 and y[j] == 0 and fold[i] == fold[j]:
                num += 1.0 if score[i] > score[j] else 0.5 if score[i] == score[j] else 0.0
                den += 1
    return num / den


def test_within_fold_auc_counts_only_pairs_that_share_a_fold_and_half_credits_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    fold = rng.integers(0, 4, 60)
    score = rng.integers(0, 5, 60).astype(float)  # many ties
    want = _brute_force_within_fold_auc(y, score, fold)
    assert fm.within_fold_auc(y, score, fold) == pytest.approx(want, abs=1e-12)
    assert fi.within_fold_auc(y, score, fold) == pytest.approx(want, abs=1e-12)
    assert np.isnan(fm.within_fold_auc(np.zeros(5, dtype=int), np.arange(5.0), np.zeros(5, dtype=int)))  # no pair


def test_a_reader_that_ranks_nothing_inside_a_fold_scores_one_half_whatever_the_fold_rates_are():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
    fold = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # fold 0 is mostly failed, fold 1 mostly resolved
    constant_within_fold = np.where(fold == 0, 0.9, 0.1)  # ranks folds, not runs
    assert fm.within_fold_auc(y, constant_within_fold, fold) == pytest.approx(0.5)


def test_the_weighted_bootstrap_auc_equals_the_auc_of_the_resampled_data_set():
    rng = np.random.default_rng(1)
    n = 48
    cluster = [f"t{i // 3}" for i in range(n)]            # 16 tasks of three attempts
    stratum = ["a" if int(c[1:]) < 6 else "b" for c in cluster]
    y = rng.integers(0, 2, n)
    fold = np.array([int(c[1:]) % 3 for c in cluster])      # attempts at a task share a fold
    score = rng.normal(size=n)
    draws = fm.BootDraws(cluster, stratum, n_boot=40, seed=7)
    boot = fm.bootstrap_point(draws, fm.Point(y, fold, {"r": score}))["r"]
    for b in range(40):
        rows = fm.expand_draw(draws, b, n)
        try:
            want = fm.within_fold_auc(y[rows], score[rows], fold[rows])
        except ValueError:
            continue
        if np.isnan(want):
            assert np.isnan(boot.draws[b])
        else:
            assert boot.draws[b] == pytest.approx(want, abs=1e-12)


def test_the_draws_resample_clusters_within_their_stratum_and_ignore_run_order():
    cluster = ["a1", "a1", "a2", "b1", "b2", "b2", "b3"]
    stratum = ["A", "A", "A", "B", "B", "B", "B"]
    draws = fm.BootDraws(cluster, stratum, n_boot=200, seed=3)
    names = sorted(set(cluster))
    totals = {s: draws.W[:, [i for i, c in enumerate(names) if c.startswith(s.lower())]].sum(axis=1)
              for s in ("A", "B")}
    assert set(totals["A"]) == {2} and set(totals["B"]) == {3}  # as many clusters drawn as the stratum holds
    order = [6, 4, 0, 2, 1, 5, 3]
    again = fm.BootDraws([cluster[i] for i in order], [stratum[i] for i in order], n_boot=200, seed=3)
    assert np.array_equal(draws.W, again.W)


def test_a_difference_is_paired_draw_by_draw_and_intervals_are_percentiles():
    a = fm.PointBoot(0.8, np.array([0.7, 0.8, 0.9, np.nan]), 10)
    b = fm.PointBoot(0.6, np.array([0.5, 0.6, 0.7, 0.6]), 10)
    d = fm.difference(a, b)
    assert d.point == pytest.approx(0.2) and np.isnan(d.draws[3])
    assert d.interval() == pytest.approx((np.quantile([0.2, 0.2, 0.2], 0.025), np.quantile([0.2] * 3, 0.975)))
    assert a.n_undefined == 1


# --- the committed values record -------------------------------------------------------------------------


def test_the_values_record_names_the_fold_file_it_was_computed_on():
    assert VALUES["meta"]["folds_sha256"] == hashlib.sha256((DATA / "folds.json").read_bytes()).hexdigest()
    assert VALUES["meta"]["seed"] == fm.SEED and VALUES["meta"]["n_boot"] == fm.N_BOOT


def test_every_contrast_of_the_record_is_the_difference_of_the_two_cells_it_names():
    for corpus, short in (("swegym", "swe"), ("tau", "tau")):
        ent = VALUES["post"][corpus]["entrants"]
        cc = VALUES["core_contrasts"][corpus]
        for key, (a, b) in {"linear": ("auditable (size+deps)", "size (flat)"),
                            "matched": ("size-spline + linear-deps", "size (spline)"),
                            "auditable_vs_full": ("auditable (size+deps)", "full")}.items():
            assert cc[key]["diff"] == pytest.approx(ent[a]["auc"] - ent[b]["auc"], abs=1e-9)
        for frac, tab in VALUES["live"][corpus]["fractions"].items():
            g = VALUES["live"][corpus]["gains"][frac]
            assert g["line"]["diff"] == pytest.approx(tab["auditable (size+deps)"]["auc"] - tab["size (flat)"]["auc"], abs=1e-9)
            assert g["curve"]["diff"] == pytest.approx(
                tab["size-spline + linear-deps"]["auc"] - tab["size (spline)"]["auc"], abs=1e-9)
    for claim in VALUES["claims"].values():
        assert claim["diff"] == pytest.approx(claim["a"] - claim["b"], abs=1e-9)
        assert claim["ci_excludes_0"] == (claim["ci_low"] > 0 or claim["ci_high"] < 0)
    T = VALUES["live"]["swegym"]["T_25_minus_100_curve"]["diff"]
    g = VALUES["live"]["swegym"]["gains"]
    assert T == pytest.approx(g["25"]["curve"]["diff"] - g["100"]["curve"]["diff"], abs=1e-9)


def test_the_last_live_prefix_is_the_detection_board_for_the_readers_both_boards_fit():
    """The 100% prefix is the whole run, so the LIVE and POST cells of one fitted reader are one number."""
    for corpus in ("swegym", "tau"):
        post = VALUES["post"][corpus]["entrants"]
        live = VALUES["live"][corpus]["fractions"]["100"]
        for name in ("size (flat)", "auditable (size+deps)", "full", "size (spline)", "size-spline + linear-deps"):
            assert live[name]["auc"] == pytest.approx(post[name]["auc"], abs=1e-12), (corpus, name)


def test_every_interval_of_the_record_holds_its_point_and_no_draw_was_undefined():
    for corpus in ("swegym", "tau"):
        cells = list(VALUES["post"][corpus]["entrants"].values())
        for tab in VALUES["live"][corpus]["fractions"].values():
            cells += list(tab.values())
        for cell in cells:
            assert cell["ci_low"] <= cell["auc"] <= cell["ci_high"]
            assert cell["n_undefined"] == 0
            assert cell["half_width"] == pytest.approx((cell["ci_high"] - cell["ci_low"]) / 2, abs=1e-12)
        pairs = {c["n_pairs"] for c in cells}
        assert len(pairs) == 1  # every entrant of a corpus is scored on the same pairs


# --- the blocks ------------------------------------------------------------------------------------------


def test_the_blocks_are_what_the_committed_record_and_caches_print():
    blocks = efb.generate_all()
    assert set(blocks) == set(efb.FILES)
    for name, text in blocks.items():
        committed = (efb.BLOCKS_DIR / efb.FILES[name])
        assert committed.is_file(), f"run python tools/emit_firstk_blocks.py to write {committed}"
        assert committed.read_text(encoding="utf-8") == text, f"{committed.name} is stale; rerun the emitter"


def test_table2_prints_six_rows_with_the_e1_definition_on_the_live_rows():
    rows = efb.table2_rows()
    assert [r.split(" & ")[0] for r in rows] == ["Over-privilege", "Early warning", "Early warning", "Localization",
                                                 "Detection", "Detection"]
    swe, tau = rows[1], rows[2]
    assert swe.split(" & ")[1:3] == ["SWE-Gym", "376"] and tau.split(" & ")[1:3] == ["tau-bench", "660"]
    rec = efb.e1_live()
    for corpus, row in (("swegym", swe), ("tau", tau)):
        means = [sum(a) / len(a) for r, a in rec["corpora"][corpus]["auc"].items() if r in rec["field_readers"]]
        assert row.endswith("%.3f & %.3f--%.3f \\\\" % (rec["floor"], min(means), max(means)))
    assert len(rec["field_readers"]) == 9 and rec["prefixes_k"] == [4, 6, 8, 12, 16, 24, 32]
    # the Gold rows are not in Table 2, and the golden board still carries them
    assert "Gold" not in " ".join(rows)
    assert sum(1 for spec in ebt._BOARDS if spec.get("gold")) == 3


def test_the_detection_rows_of_table2_are_the_first_k_cells_of_the_board():
    preamble, blocks = ebt.read_board(efb.board_text())
    for corpus, header in (("swegym", "[POST] post_detection :: swegym"), ("tau", "[POST] post_detection :: tau")):
        for name, row in blocks[header].items():
            assert f"{row['roc_auc']:.3f}" == f"{VALUES['post'][corpus]['entrants'][name]['auc']:.3f}"


def test_the_41_row_table_has_the_manuscripts_groups_in_its_order():
    block = efb.all_contrasts_block()
    rows = [line for line in block.splitlines() if "$[" in line and line.endswith(r"\\")]
    assert len(rows) == 41
    heads = re.findall(r"\\texttt\{([a-z0-9\\_]+)\} \$\\cdot\$", block)
    assert [h.replace("\\_", "_") for h in heads] == [f for f, _ in efb.layout()["families"]]


def test_the_stats_record_changes_only_the_fold_based_claims():
    import emit_stats_table as es

    old = {c["id"]: c for c in es.load()["claims"]}
    new = {c["id"]: c for c in json.loads(efb.stats_json_text())["claims"]}
    assert old.keys() == new.keys()
    moved = {cid for cid in old if old[cid] != new[cid]}
    assert all(new[cid].get("firstk") is True for cid in moved)
    assert {cid for cid in new if new[cid].get("firstk")} == moved
    # the eleven comparisons of the 41-row table, the 40 LIVE bar cells, and the seven later-prefix ECOD contrasts
    assert {old[cid]["family"] for cid in moved} == {
        "post_detection_auc", "live_swegym_25_auc", "live_swegym_threshold_auc", "live_tau_threshold_auc",
        "live_tau_auditable_ecod_auc", "live_swegym_auditable_ecod_later_auc"}
    assert len(moved) == 58 and sum(1 for cid in moved if ".bar." in cid) == 40
    assert {c["id"] for c in new.values() if c["family"] in ("post_detection_auc", "live_swegym_25_auc")} <= moved


def test_the_first_k_board_differs_from_the_golden_only_where_the_manuscript_hand_edits_it():
    golden = efb.golden_board().splitlines()
    first = efb.board_text().splitlines()
    assert len(golden) == len(first)
    changed = [(g, f) for g, f in zip(golden, first) if g != f]
    assert changed
    for g, f in changed:
        assert (re.match(r"\s+\S.*\s[0-9.]+(\s+[0-9.]+)*(\s+(>?[0-9]+%))?$", g) and re.match(r"\s+\S", f)) \
            or g.startswith("- Detection") or g.startswith("- Unsupervised AD arena") or g.startswith("- LIVE streaming (early")
    assert not any(g.startswith(("[PRE]", "CatchBench", "PRE over_privilege")) for g, _ in changed)


def test_the_reading_lines_quote_the_record():
    board = efb.board_text()
    swe = VALUES["core_contrasts"]["swegym"]["linear"]
    assert f"{swe['diff']:+.3f} on SWE-Gym (95% CI [{swe['ci_low']:.3f}, {swe['ci_high']:.3f}]" in board
    assert "paired cluster bootstrap on the first-k folds" in board


def test_the_live_stream_caption_names_the_highest_tau_bench_cell():
    block = efb.live_stream_block()
    tau_cells = [float(x) for line in block.split(r"\emph{tau-bench}")[1].splitlines()
                 for x in re.findall(r"\b0\.\d{3}\b", line) if "&" in line]
    assert max(tau_cells) == 0.649 and "is 0.649" in block


def test_a_synthetic_manuscript_made_of_the_blocks_passes_the_check_and_a_moved_number_fails_it(tmp_path):
    blocks = efb.generate_all()
    (tmp_path / "figure").mkdir()
    for name in ("board", "stats_json", "size_control", "pygod_seeds"):
        (tmp_path / "figure" / efb.FILES[name]).write_text(blocks[name], encoding="utf-8")
    rows = "\n".join(["Board & Corpus & Size & Metric & Floor & Field \\\\"] + blocks["table2"].splitlines())
    (tmp_path / "03_benchmark.tex").write_text(
        "\\begin{table}\n\\caption{x}\n\\label{tab:boards}\n\\begin{tabular}{l}\n" + rows + "\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8")
    appendix = "\n".join([blocks["all_contrasts"], blocks["core_contrasts"], blocks["live_stream"], blocks["det"]])
    (tmp_path / "09_appendix.tex").write_text(appendix, encoding="utf-8")
    assert efb.check(tmp_path) == 0
    moved = appendix.replace("SWE-Gym & Linear & $+0.206$", "SWE-Gym & Linear & $+0.207$")
    assert moved != appendix
    (tmp_path / "09_appendix.tex").write_text(moved, encoding="utf-8")
    assert efb.check(tmp_path, ["core_contrasts"]) == 1
    (tmp_path / "09_appendix.tex").write_text(appendix.replace("regenerate with: python tools/emit_firstk_blocks.py",
                                                               "regenerate with: g0/other.py", 1), encoding="utf-8")
    assert efb.check(tmp_path, ["all_contrasts"]) == 1  # a stale regeneration command is a finding too


@pytest.mark.parametrize("script,flag_name,fragment", [
    ("emit_boards_table.py", "table2", "Early warning & SWE-Gym & 376"),
    ("emit_stats_table.py", "all_contrasts", "tab:all-contrasts"),
    ("emit_core_contrasts.py", "core_contrasts", "tab:core-contrasts"),
    ("emit_live_prefix_table.py", "live_stream", "tab:live-stream"),
    ("emit_live_size_audit_table.py", "size_control", "% temporal: T = D(swegym, 0.25)"),
], ids=["table2", "all_contrasts", "core_contrasts", "live_stream", "size_control"])
def test_each_emitter_prints_its_first_k_block_with_the_flag(script, flag_name, fragment):
    env = dict(os.environ)
    env.pop("CATCHBENCH_PAPER_DIR", None)
    done = subprocess.run([sys.executable, "-I", str(TOOLS / script), "--firstk"], capture_output=True, text=True,
                          env={**env, "PYTHONPATH": str(ROOT / "src")}, check=False)
    assert done.returncode == 0, done.stderr
    assert fragment in done.stdout
    if flag_name != "table2":
        assert done.stdout == efb.generate_all()[flag_name]


def test_a_check_with_the_flag_and_no_paper_directory_is_refused():
    env = {k: v for k, v in os.environ.items() if k != "CATCHBENCH_PAPER_DIR"}
    done = subprocess.run([sys.executable, "-I", str(TOOLS / "emit_core_contrasts.py"), "--firstk", "--check"],
                          capture_output=True, text=True, env={**env, "PYTHONPATH": str(ROOT / "src")}, check=False)
    assert done.returncode == 2 and "--check needs --paper" in done.stderr


def test_the_seed_record_covers_every_detector_and_seed_on_both_corpora():
    record = efb.seed_record()
    for corpus, runs in (("swegym", 376), ("tau", 660)):
        entry = record["detection"][corpus]
        assert entry["runs"] == runs
        assert set(entry["detectors"]) == set(efb.PYGOD)
        for det in entry["detectors"].values():
            assert len(det["roc_auc"]["values"]) == len(det["pooled_roc_auc"]["values"]) == 20
            assert det["roc_auc"]["min"] <= det["roc_auc"]["mean"] <= det["roc_auc"]["max"]
            assert det["seeds"]["0"]["roc_auc"] == det["roc_auc"]["values"][0]


# --- cross-repository and recomputation (skipped where their inputs are absent) --------------------------


def test_the_manuscripts_first_k_blocks_are_current():
    """The manuscript's copy of every fold-based block equals the one this repository prints."""
    configured = os.environ.get("CATCHBENCH_PAPER_DIR")
    if not configured:
        pytest.skip("set CATCHBENCH_PAPER_DIR to run the cross-repository integration check")
    assert efb.check(Path(configured)) == 0


def test_the_committed_values_record_is_what_the_code_computes_from_the_corpora():
    """Refit the supervised entrants on the cached corpora and compare with the committed record.

    A subprocess, because the graph stack must load torch before numpy and this module imports numpy first.
    """
    if importlib.util.find_spec("torch") is None:
        pytest.skip("Recomputing the first-k record requires torch")
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, str(TOOLS / "firstk_values.py"), "--check"], capture_output=True,
                          text=True, env=env, check=False, timeout=900)
    if done.returncode == 3:
        pytest.skip("GRADE, torch, or the cached corpora are absent: " + done.stdout.strip().splitlines()[-1][:160])
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]


def test_the_seed_packer_refuses_swegym_vectors_scored_on_another_board(tmp_path):
    """A resumed sweep keeps its SWE-Gym vectors under the board identity, so ``pack`` cannot label vectors
    left by a sweep of the other board, which has the same labels and shapes, as the active board's.

    A subprocess, because the tool loads torch before numpy and this module imports numpy first.
    """
    if importlib.util.find_spec("torch") is None:
        pytest.skip("The seed packer imports torch")
    script = (
        "import sys, numpy as np\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "import firstk_scores as fs\n"
        "out = Path(sys.argv[1])\n"
        "(out / 'pygod_seed').mkdir(parents=True)\n"
        "for d in fs.DETECTORS:\n"
        "    for s in fs.SEEDS:\n"
        "        np.save(out / 'pygod_seed' / (fs.seed_name('swegym', d, s) + '.npy'), np.zeros(376))\n"
        "try:\n"
        "    fs.pack(out, ('swegym',))\n"
        "except SystemExit as e:\n"
        "    print('refused', e)\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n"
    )
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path), str(TOOLS)], capture_output=True,
                          text=True, env=env, check=False, timeout=300)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    assert "refused missing" in done.stdout
    assert not (tmp_path / "pygod_seed_swegym.npz").exists()


def test_a_tau_only_splice_keeps_the_base_board_and_needs_its_fold_file():
    """A splice that leaves SWE-Gym untouched must not relabel the base record's SWE-Gym results with the partial
    record's board, and must refuse a partial record computed on another fold file."""
    from catchbench.firstk import splice_values

    def record(board, digest, value):
        return {"meta": {"numpy": "x", "folds_sha256": digest, "swegym_board": board,
                         "swegym_board_identity": board + "-id", "seconds": {"gsafeguard_tau": value}},
                "post": {"swegym": value, "tau": value}, "live": {"swegym": value, "tau": value},
                "core_contrasts": {"swegym": value, "tau": value}, "claims": {"det.tau.a": value}}

    base = record("shard-order", "folds-a", 1)
    out = splice_values(base, record("balanced", "folds-a", 2), ("tau",))
    assert out["meta"]["swegym_board"] == "shard-order"
    assert out["meta"]["swegym_board_identity"] == "shard-order-id"
    assert out["post"] == {"swegym": 1, "tau": 2}
    with pytest.raises(ValueError, match="fold file"):
        splice_values(base, record("balanced", "folds-b", 2), ("tau",))


def test_first_k_claims_keep_no_field_of_the_earlier_test():
    """A first-k claim holds its own estimate and interval; the earlier record's verdict, Holm p, clustered
    interval, and reproduction diagnostic describe another estimand and are dropped."""
    earlier = efb.EARLIER_TEST_FIELDS
    claims = [c for c in efb.stats_record()["claims"] if c.get("firstk")]
    assert claims and any(c["id"].startswith("det.tau.") for c in claims)
    for c in claims:
        assert c["test"] is None and not any(k in c for k in earlier), c["id"]


def test_the_record_check_compares_the_board_and_fold_identity():
    """A record relabelled with the other board's name, identity, or fold digest differs from the committed one,
    though every number agrees, and so does a flipped interval decision or a nonfinite difference.

    A subprocess, because the tool loads torch before numpy and this module imports numpy first.
    """
    if importlib.util.find_spec("torch") is None:
        pytest.skip("tools/firstk_values.py imports torch")
    script = (
        "import json, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import firstk_values as fv\n"
        "committed = json.loads(open(sys.argv[2], encoding='utf-8').read())\n"
        "assert fv.compare(committed, committed, 0.0) == []\n"
        "for key in ('swegym_board', 'swegym_board_identity', 'folds_sha256'):\n"
        "    relabelled = {**committed, 'meta': {**committed['meta'], key: 'something else'}}\n"
        "    assert fv.compare(relabelled, committed, 0.0) == [\n"
        "        f\"/meta/{key}: fresh 'something else', committed {committed['meta'][key]!r}\"], key\n"
        "claim = committed['claims']['det.swe.auditable.vs.size']\n"
        "for field, value in (('ci_excludes_0', not claim['ci_excludes_0']), ('ci_excludes_0', int(claim['ci_excludes_0'])),\n"
        "                     ('diff', float('nan'))):\n"
        "    changed = json.loads(json.dumps(committed))\n"
        "    changed['claims']['det.swe.auditable.vs.size'][field] = value\n"
        "    assert fv.compare(changed, committed, 1.0), field\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, "-c", script, str(TOOLS), str(ROOT / "data" / "firstk" / "firstk_values.json")],
                          capture_output=True, text=True, env=env, check=False, timeout=300)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]


def test_the_first_k_record_names_its_own_schema():
    """The shipped first-k record declares the first-k schema, and each claim meets the branch of that schema it
    falls in: a first-k claim has the first-k fields and none of the earlier test's, every other claim the
    ordering-claim audit's required fields."""
    schema = efb.firstk_json_schema()
    record = json.loads((ROOT / "data" / "firstk" / "blocks" / "statistical_tests_results.json")
                        .read_text(encoding="utf-8"))
    assert record["schema_version"] == schema["properties"]["schema_version"]["const"] == efb.FIRSTK_SCHEMA_VERSION
    assert set(schema["required"]) <= set(record)
    items = schema["properties"]["claims"]["items"]
    firstk, earlier = items["then"], items["else"]
    assert earlier["properties"]["verdict"] and "verdict" in earlier["required"]
    n_firstk = 0
    for c in record["claims"]:
        if "firstk" in c:
            n_firstk += 1
            assert set(firstk["required"]) <= set(c) and c["firstk"] is True and c["test"] is None, c["id"]
            assert not any(set(alt["required"]) <= set(c) for alt in firstk["not"]["anyOf"]), c["id"]
        else:
            assert set(earlier["required"]) <= set(c), c["id"]
            assert c["verdict"] in earlier["properties"]["verdict"]["enum"], c["id"]
    assert n_firstk == sum(1 for c in efb.stats_record()["claims"] if c.get("firstk"))
    by_id = {c["id"]: c for c in record["claims"]}
    allowed = schema["properties"]["comparison_families"]["items"]["properties"]["correction"]["enum"]
    for family in record["comparison_families"]:
        members_firstk = [bool(by_id[cid].get("firstk")) for cid in family["claim_ids"]]
        assert family["correction"] in allowed, family["id"]
        assert (family["correction"] is None) == all(members_firstk), family["id"]
    meta = json.loads((ROOT / "data" / "firstk" / "firstk_values.json").read_text(encoding="utf-8"))["meta"]
    assert record["settings"]["firstk"]["bootstrap_seed"] == meta["seed"]
    assert "tau_task_clustering" not in record["settings"] and "swegym_board_splice" not in record
    assert record["settings"]["firstk"]["numpy"] == meta["numpy"] and "package_versions" not in record["settings"]
    tau_units = {json.dumps(c["variance_axes"]["run_sampling"]["n_clusters"]) for c in record["claims"]
                 if c.get("firstk") and c["id"].startswith(("det.tau.", "live.tau."))}
    assert tau_units == {"165"}
    assert not {"holm_monotonicity", "clustered_endpoint_proximity"} & {e["id"] for e in record["audit_corrections"]}
