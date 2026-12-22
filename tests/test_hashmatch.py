"""Focused unit and integration tests for paper/hashmatch.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper import hashmatch  # noqa: E402
from paper.boards import TAUBENCH, Board, Run  # noqa: E402


def _make_run(agent: str, domain: str, task_id: str, label: int, n_steps: int = 10) -> Run:
    return Run(
        corpus=TAUBENCH,
        key=(agent, domain, task_id),
        label=label,
        n_steps=n_steps,
        agent_model=agent,
        domain=domain,
        task_id=task_id,
    )


def test_task_equal_ties_half_and_exact_filtering():
    runs = [
        # Task 1 (airline): 2 fails, 1 pass; only a1 shares SHA with a3
        _make_run("a1", "airline", "1", 1),
        _make_run("a2", "airline", "1", 1),
        _make_run("a3", "airline", "1", 0),
        # Task 2 (retail): 1 fail, 1 pass; same SHA
        _make_run("a1", "retail", "2", 1),
        _make_run("a3", "retail", "2", 0),
        # Task 3 (retail): mixed but NO shared SHA
        _make_run("a1", "retail", "3", 1),
        _make_run("a3", "retail", "3", 0),
        # Task 4 (airline): all passed (ineligible)
        _make_run("a1", "airline", "4", 0),
        _make_run("a3", "airline", "4", 0),
    ]
    board = Board(TAUBENCH, runs)
    c2_hashes = {
        "a1|airline|1": "h1",
        "a2|airline|1": "h2",
        "a3|airline|1": "h1",
        "a1|retail|2": "h3",
        "a3|retail|2": "h3",
        "a1|retail|3": "h4",
        "a3|retail|3": "h5",
        "a1|airline|4": "h6",
        "a3|airline|4": "h6",
    }
    tasks = hashmatch.build_task_groups(board, c2_hashes)
    assert len(tasks) == 4
    by_id = {t["task_id"]: t for t in tasks}
    assert len(by_id["airline|1"]["all_pairs"]) == 2
    assert len(by_id["airline|1"]["exact_pairs"]) == 1
    assert len(by_id["retail|2"]["exact_pairs"]) == 1
    assert len(by_id["retail|3"]["all_pairs"]) == 1
    assert len(by_id["retail|3"]["exact_pairs"]) == 0
    assert len(by_id["airline|4"]["all_pairs"]) == 0

    scores = {
        "gpt62sol": {
            # Task 1: a1=50, a2=10, a3=50 -> all_pairs credit=(0.5+0)/2=0.25, exact=0.5
            # Task 2: a1=80, a3=20 -> credit=1.0
            # Task 3: a1=10, a3=90 -> credit=0.0
            "C2": {
                "a1|airline|1": 50.0, "a2|airline|1": 10.0, "a3|airline|1": 50.0,
                "a1|retail|2": 80.0, "a3|retail|2": 20.0,
                "a1|retail|3": 10.0, "a3|retail|3": 90.0,
                "a1|airline|4": 0.0, "a3|airline|4": 0.0,
            },
            # k4: Task 1 all=0.0, exact=0.0; Task 2=0.5 (tie); Task 3=1.0
            "k4": {
                "a1|airline|1": 10.0, "a2|airline|1": 10.0, "a3|airline|1": 20.0,
                "a1|retail|2": 50.0, "a3|retail|2": 50.0,
                "a1|retail|3": 90.0, "a3|retail|3": 10.0,
                "a1|airline|4": 0.0, "a3|airline|4": 0.0,
            },
            # post: every failed beats passed -> 1.0 on every task
            "post": {
                "a1|airline|1": 90.0, "a2|airline|1": 90.0, "a3|airline|1": 10.0,
                "a1|retail|2": 90.0, "a3|retail|2": 10.0,
                "a1|retail|3": 90.0, "a3|retail|3": 10.0,
                "a1|airline|4": 0.0, "a3|airline|4": 0.0,
            },
        }
    }

    res_all = hashmatch.evaluate_subset(tasks, "all_pairs", scores, judges=("gpt62sol",), n_boot=200, seed=7)
    res_ex = hashmatch.evaluate_subset(tasks, "exact_pairs", scores, judges=("gpt62sol",), n_boot=200, seed=7)

    assert res_all["n_tasks"] == 3
    assert res_all["n_pairs"] == 4
    j_all = res_all["judges"]["gpt62sol"]
    assert j_all["views"]["C2"]["point"] == pytest.approx((0.25 + 1.0 + 0.0) / 3.0)
    assert j_all["views"]["C2"]["n_ties"] == 1
    assert j_all["views"]["k4"]["point"] == pytest.approx((0.0 + 0.5 + 1.0) / 3.0)
    assert j_all["views"]["post"]["point"] == pytest.approx(1.0)
    assert j_all["paired_diffs"]["post_minus_k4"]["point"] == pytest.approx(0.5)

    assert res_ex["n_tasks"] == 2
    assert res_ex["n_pairs"] == 2
    j_ex = res_ex["judges"]["gpt62sol"]
    assert j_ex["views"]["C2"]["point"] == pytest.approx((0.5 + 1.0) / 2.0)
    assert j_ex["views"]["k4"]["point"] == pytest.approx((0.0 + 0.5) / 2.0)
    assert j_ex["paired_diffs"]["post_minus_k4"]["point"] == pytest.approx(0.75)

    # Exact-SHA direction counts: a1>a3 twice
    assert res_ex["directions"]["failed_gt_passed"] == {"a1>a3": 2}
    assert res_ex["directions"]["per_model"]["a1"]["net_failed_minus_passed"] == 2
    assert res_ex["directions"]["per_model"]["a3"]["net_failed_minus_passed"] == -2


def test_within_domain_bootstrap_preserves_domain_counts_and_is_order_independent():
    ids = ["airline|1", "airline|2", "retail|1", "retail|2", "retail|3"]
    doms = ["airline", "airline", "retail", "retail", "retail"]
    w1 = hashmatch.task_weights_within_domain(ids, doms, n_boot=500, seed=123)
    assert w1.shape == (500, 5)
    assert np.all(w1[:, :2].sum(axis=1) == 2)
    assert np.all(w1[:, 2:].sum(axis=1) == 3)

    perm = [3, 1, 4, 0, 2]
    ids_p = [ids[i] for i in perm]
    doms_p = [doms[i] for i in perm]
    w2 = hashmatch.task_weights_within_domain(ids_p, doms_p, n_boot=500, seed=123)
    assert np.array_equal(w1[:, perm], w2)


def test_cli_runs_on_released_data_and_matches_known_counts():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])}
    done = subprocess.run(
        [sys.executable, "-B", "-m", "paper.hashmatch"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(done.stdout)
    assert report["corpus"] == "taubench"
    assert report["bootstrap"]["n_boot"] == 10_000
    assert report["judges"] == ["gpt62sol", "claudeopus55", "gemini4neon"]

    all_s = report["subsets"]["all_task_matched"]
    ex_s = report["subsets"]["exact_request_sha"]
    assert all_s["n_tasks"] == 68
    assert all_s["n_pairs"] == 229
    assert ex_s["n_tasks"] == 38
    assert ex_s["n_pairs"] == 77
    assert ex_s["n_tasks_by_domain"] == {"airline": 18, "retail": 20}

    # All three frontier judges show positive paired POST - k4 on both subsets.
    for subset in (all_s, ex_s):
        for j in report["judges"]:
            d = subset["judges"][j]["paired_diffs"]["post_minus_k4"]
            assert d["ci_low"] <= d["point"] <= d["ci_high"]
            assert d["ci_low"] > 0.0
            assert d["ci_excludes_0"] is True
            assert d["n_undefined"] == 0
            # Verify point diff equals post - k4 within rounding tolerance.
            v_post = subset["judges"][j]["views"]["post"]["point"]
            v_k4 = subset["judges"][j]["views"]["k4"]["point"]
            assert d["point"] == pytest.approx(v_post - v_k4, abs=2e-6)

    # Direction counts sum to n_pairs and match per-model appearances.
    for subset in (all_s, ex_s):
        assert sum(subset["directions"]["failed_gt_passed"].values()) == subset["n_pairs"]
        assert sum(m["failed"] for m in subset["directions"]["per_model"].values()) == subset["n_pairs"]
        assert sum(m["passed"] for m in subset["directions"]["per_model"].values()) == subset["n_pairs"]

    # Deterministic across repeated runs.
    done2 = subprocess.run(
        [sys.executable, "-B", "-m", "paper.hashmatch", "--n-boot", "200"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    done3 = subprocess.run(
        [sys.executable, "-B", "-m", "paper.hashmatch", "--n-boot", "200"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert done2.stdout == done3.stdout
