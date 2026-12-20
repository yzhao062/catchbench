"""Contract tests for the CatchBench SWE-Gym board selector and stale-file identity guard."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from catchbench import firstk
from catchbench import fold_injection as fi
from catchbench import swegym_board as sb

ROOT = Path(__file__).resolve().parents[1]
FIRSTK_DATA = ROOT / "data" / "firstk"


def _load_swegym_or_skip(board: str):
    """Load SWE-Gym runs for ``board`` offline, skipping if shards or dependencies are absent."""
    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        return sb.load_swegym_runs(board=board)
    except (ImportError, OSError) as exc:
        pytest.skip(f"pinned SWE-Gym shards unavailable offline: {type(exc).__name__}: {exc}")
    finally:
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


# --------------------------------------------------------------------------------------------------
# Board selector & frozen key list (always offline)
# --------------------------------------------------------------------------------------------------


def test_board_version_resolves_argument_env_and_default(monkeypatch):
    monkeypatch.delenv(sb.BOARD_ENV, raising=False)
    assert sb.swegym_board_version() == sb.BALANCED

    monkeypatch.setenv(sb.BOARD_ENV, sb.SHARD_ORDER)
    assert sb.swegym_board_version() == sb.SHARD_ORDER
    assert sb.swegym_board_version(sb.BALANCED) == sb.BALANCED

    with pytest.raises(ValueError, match="unknown SWE-Gym board"):
        sb.swegym_board_version("invalid-board")

    monkeypatch.setenv(sb.BOARD_ENV, "bogus")
    with pytest.raises(ValueError, match="unknown SWE-Gym board"):
        sb.swegym_board_version()


def test_frozen_balanced_keys_are_shipped_and_repository_balanced():
    keys = sb.frozen_balanced_keys()
    folds = json.loads((FIRSTK_DATA / "folds.json").read_text(encoding="utf-8"))
    shipped = folds["corpora"]["swegym"]

    assert len(keys) == 376
    assert len(set(keys)) == 376
    assert shipped["keys"] == keys
    assert shipped["board_identity"] == sb.keys_identity(keys)
    assert sb.swegym_board_identity(sb.SHARD_ORDER) == sb.SHARD_ORDER_IDENTITY
    assert sb.swegym_board_identity(sb.BALANCED) == sb.keys_identity(keys)
    assert sb.swegym_board_identity(sb.SHARD_ORDER) != sb.swegym_board_identity(sb.BALANCED)

    pass_repos = Counter(k.split("|", 1)[1].split("__")[0] for k in keys[:188])
    fail_repos = Counter(k.split("|", 1)[1].split("__")[0] for k in keys[188:])
    assert len(pass_repos) == 11
    assert pass_repos == fail_repos


# --------------------------------------------------------------------------------------------------
# Stale-file guard (always offline)
# --------------------------------------------------------------------------------------------------


def _legacy_014_files(tmp_path):
    """Fold and score files in the 0.1.4 layout: the shipped files with the SWE-Gym board identity removed."""
    folds = json.loads((FIRSTK_DATA / "folds.json").read_text(encoding="utf-8"))
    folds["corpora"]["swegym"].pop("board_identity", None)
    fold_path = tmp_path / "folds_014.json"
    fold_path.write_text(json.dumps(folds), encoding="utf-8")
    labels = np.asarray(folds["corpora"]["swegym"]["labels"])
    npz_path = tmp_path / "unsup_swegym_014.npz"
    np.savez_compressed(npz_path, **{"pyod-flatten (ECOD)": np.zeros((1, 376))})
    meta_path = tmp_path / "unsup_swegym_014.json"
    meta_path.write_text(json.dumps({"n": 376}), encoding="utf-8")
    return fold_path, labels, npz_path, meta_path


def test_guard_accepts_legacy_014_files_on_shard_order_and_refuses_on_balanced(tmp_path, monkeypatch):
    fold_path, labels, npz_path, meta_path = _legacy_014_files(tmp_path)

    monkeypatch.setenv(sb.BOARD_ENV, sb.SHARD_ORDER)
    assignment = fi.load(fold_path)
    assert len(assignment.fold_ids(labels)) == 376
    assert "pyod-flatten (ECOD)" in sb.load_scores_npz(npz_path, corpus="swegym")
    assert sb.load_scores_meta(meta_path, corpus="swegym")["n"] == 376

    monkeypatch.delenv(sb.BOARD_ENV, raising=False)  # the default board is the balanced one
    with pytest.raises(ValueError, match="missing board_identity"):
        fi.load(fold_path)
    with pytest.raises(ValueError, match="missing board_identity"):
        firstk.install(fold_path)
    with pytest.raises(ValueError, match="missing board_identity"):
        assignment.fold_ids(labels)
    with pytest.raises(ValueError, match="missing board_identity"):
        firstk.load_spec(fold_path)
    with pytest.raises(ValueError, match="missing board_identity"):
        sb.load_scores_npz(npz_path, corpus="swegym")
    with pytest.raises(ValueError, match="missing board_identity"):
        sb.load_scores_meta(meta_path, corpus="swegym")
    firstk.uninstall()


def test_a_tau_read_of_the_fold_file_does_not_depend_on_the_swegym_board(monkeypatch):
    """A tau-only rebuild reads the tau part of the shipped fold file under either board; reading the SWE-Gym
    part under the other board is refused."""
    monkeypatch.setenv(sb.BOARD_ENV, "shard-order")
    assert len(firstk.load_spec(corpus="tau")["corpora"]["tau"]["labels"]) == 660
    with pytest.raises(ValueError, match="does not match active"):
        firstk.load_spec(corpus="swegym")


def test_a_tau_only_value_computation_installs_the_tau_folds_under_either_board(monkeypatch):
    """compute_values(corpora=("tau",)) installs the tau folds alone, so the SWE-Gym board selector does not
    bear on it; a computation that reads SWE-Gym under the other board is refused."""
    monkeypatch.setenv(sb.BOARD_ENV, "shard-order")
    try:
        spec = firstk.install_for(("tau",), board="shard-order")
        tau = spec["corpora"]["tau"]
        assert fi.active().fold_ids(tau["labels"]).tolist() == tau["fold"]
        assert set(fi.active().corpora) == {"tau"}
        with pytest.raises(ValueError, match="does not match active"):
            firstk.install_for(("swegym", "tau"), board="shard-order")
    finally:
        firstk.uninstall()


def test_shipped_files_carry_the_balanced_identity(monkeypatch):
    monkeypatch.delenv(sb.BOARD_ENV, raising=False)
    labels = np.asarray(firstk.load_spec()["corpora"]["swegym"]["labels"])
    assert len(fi.load(FIRSTK_DATA / "folds.json").fold_ids(labels)) == 376
    for name in ("unsup_swegym.npz", "pygod_seed_swegym.npz"):
        assert len(sb.load_scores_npz(FIRSTK_DATA / "scores" / name, corpus="swegym")) > 1
    assert sb.load_scores_meta(FIRSTK_DATA / "scores" / "unsup_swegym.json", corpus="swegym")["n"] == 376
    monkeypatch.setenv(sb.BOARD_ENV, sb.SHARD_ORDER)
    with pytest.raises(ValueError, match="does not match active"):
        fi.load(FIRSTK_DATA / "folds.json")


def test_guard_checks_recorded_identity_on_fold_and_score_files(tmp_path, monkeypatch):
    folds_data = json.loads((FIRSTK_DATA / "folds.json").read_text(encoding="utf-8"))
    shard_id = sb.swegym_board_identity(sb.SHARD_ORDER)
    bal_id = sb.swegym_board_identity(sb.BALANCED)
    labels = np.asarray(folds_data["corpora"]["swegym"]["labels"])

    for label, identity, valid_board, invalid_board in (
        ("shard", shard_id, sb.SHARD_ORDER, sb.BALANCED),
        ("balanced", bal_id, sb.BALANCED, sb.SHARD_ORDER),
    ):
        payload = json.loads(json.dumps(folds_data))
        payload["corpora"]["swegym"]["board_identity"] = identity
        fold_path = tmp_path / f"folds_{label}.json"
        fold_path.write_text(json.dumps(payload), encoding="utf-8")

        npz_path = tmp_path / f"unsup_{label}.npz"
        np.savez_compressed(
            npz_path,
            board_identity=np.asarray(identity, dtype="U64"),
            random=np.zeros((1, 376)),
        )
        meta_path = tmp_path / f"unsup_{label}.json"
        meta_path.write_text(json.dumps({"board_identity": identity}), encoding="utf-8")

        monkeypatch.setenv(sb.BOARD_ENV, valid_board)
        loaded = fi.load(fold_path)
        assert len(loaded.fold_ids(labels)) == 376
        assert "random" in sb.load_scores_npz(npz_path, corpus="swegym")
        assert sb.load_scores_meta(meta_path, corpus="swegym")["board_identity"] == identity

        monkeypatch.setenv(sb.BOARD_ENV, invalid_board)
        with pytest.raises(ValueError, match="does not match active"):
            fi.load(fold_path)
        with pytest.raises(ValueError, match="does not match active"):
            loaded.fold_ids(labels)
        with pytest.raises(ValueError, match="does not match active"):
            sb.load_scores_npz(npz_path, corpus="swegym")
        with pytest.raises(ValueError, match="does not match active"):
            sb.load_scores_meta(meta_path, corpus="swegym")

    # A bogus identity is rejected on both boards.
    bogus_fold = json.loads(json.dumps(folds_data))
    bogus_fold["corpora"]["swegym"]["board_identity"] = "0" * 64
    bogus_path = tmp_path / "folds_bogus.json"
    bogus_path.write_text(json.dumps(bogus_fold), encoding="utf-8")
    for board in sb.BOARDS:
        monkeypatch.setenv(sb.BOARD_ENV, board)
        with pytest.raises(ValueError, match="does not match active"):
            fi.load(bogus_path)


def test_guard_leaves_tau_only_files_unaffected_on_balanced_board(tmp_path, monkeypatch):
    folds_data = json.loads((FIRSTK_DATA / "folds.json").read_text(encoding="utf-8"))
    tau_only = {"n_folds": folds_data["n_folds"], "corpora": {"tau": folds_data["corpora"]["tau"]}}
    tau_path = tmp_path / "folds_tau.json"
    tau_path.write_text(json.dumps(tau_only), encoding="utf-8")

    monkeypatch.setenv(sb.BOARD_ENV, sb.BALANCED)
    loaded = fi.load(tau_path)
    tau_labels = np.asarray(tau_only["corpora"]["tau"]["labels"])
    assert len(loaded.fold_ids(tau_labels)) == len(tau_labels)
    tau_scores = sb.load_scores_npz(FIRSTK_DATA / "scores" / "unsup_tau.npz", corpus="tau")
    assert "random" in tau_scores


# --------------------------------------------------------------------------------------------------
# Call-site routing through the selector (always offline, stubbed runs)
# --------------------------------------------------------------------------------------------------


def _synthetic_runs():
    def make_steps(n_steps: int):
        steps = [{"idx": 0, "agent": "agent", "kind": "decision", "deps": []}]
        for i in range(1, n_steps):
            steps.append({
                "idx": i,
                "agent": "env",
                "kind": "tool_call",
                "deps": [i - 1],
                "cmd": "str_replace_editor",
                "file": "a.py",
                "kind_fs": "write" if i % 2 else "read",
            })
        return steps

    return [
        {"resolved": 1, "steps": make_steps(5), "run_id": "r1", "instance_id": "org__repo-1"},
        {"resolved": 0, "steps": make_steps(6), "run_id": "r1", "instance_id": "org__repo-2"},
    ]


def test_every_swegym_consumer_routes_through_the_board_selector(monkeypatch):
    from catchbench import detection, gold, live, post_generalization_audit as pga

    seen: list[tuple[str, str | None]] = []
    stub_runs = _synthetic_runs()

    def fake_loader(board=None):
        resolved = sb.swegym_board_version(board)
        seen.append(("load", resolved))
        return stub_runs

    monkeypatch.setattr(detection, "load_swegym_runs", fake_loader)
    monkeypatch.setattr(live, "load_swegym_runs", fake_loader)
    monkeypatch.setattr(gold, "load_swegym_runs", fake_loader)
    monkeypatch.setattr(sb, "load_swegym_runs", fake_loader)
    monkeypatch.setattr(gold, "_CLEAN_CACHE", {})
    monkeypatch.setenv(sb.BOARD_ENV, sb.BALANCED)

    post = detection.PostDetection("swegym")
    post.setup()
    assert post.swegym_board == sb.BALANCED
    assert post.y.tolist() == [0, 1]

    stream = live.LiveStreaming("swegym")
    stream.setup()
    assert stream.swegym_board == sb.BALANCED
    assert stream.y.tolist() == [0, 1]

    clean = gold._load_clean_runs()
    assert len(clean) == 1

    gold_loc = gold.GoldLocalization()
    gold_loc.setup()
    assert gold_loc.swegym_board == sb.BALANCED

    gold_attr = gold.GoldAttribution()
    gold_attr.setup()
    assert gold_attr.swegym_board == sb.BALANCED

    stale = live.LiveStaleState()
    stale.setup()
    assert stale.swegym_board == sb.BALANCED

    overlap = pga.swegym_issue_overlap(["org__repo-1", "other__repo-9"])
    assert overlap["board"] == sb.BALANCED
    assert overlap["shared_issues"] == ["org__repo-1"]
    assert overlap["n_swegym_rows"] == 2

    identities = detection.run_identities(post)
    assert identities["available"] is True
    assert identities["board"] == sb.BALANCED
    assert identities["instance_id"] == ["org__repo-1", "org__repo-2"]

    assert [b for _, b in seen] == [sb.BALANCED] * 5


# --------------------------------------------------------------------------------------------------
# Shard-backed checks (skipped cleanly when pinned SWE-Gym shards are not cached)
# --------------------------------------------------------------------------------------------------


def test_balanced_selector_reproduces_frozen_key_list():
    runs = _load_swegym_or_skip(sb.BALANCED)
    keys = [f"{r['run_id']}|{r['instance_id']}" for r in runs]
    assert keys == sb.frozen_balanced_keys()
    assert [r["resolved"] for r in runs] == [1] * 188 + [0] * 188


def test_shard_order_selector_is_identical_to_grade_load_runs(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    runs = _load_swegym_or_skip(sb.SHARD_ORDER)
    firstk.use_local_snapshots()
    import agent_graph_swegym as sw

    original_shards = sw._shards
    try:
        grade_runs = sw.load_runs()
    finally:
        sw._shards = original_shards
    assert [{"resolved": r["resolved"], "steps": r["steps"]} for r in runs] == grade_runs
