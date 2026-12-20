"""Compute survivor-matched M3 (at k vs POST on the same active runs) for fixed/fitted readers,
plus C2 request-only AUCs for the three frontier judges and saved request-TF-IDF AUCs on tau-bench.

Vendored from experiments/catchbench-impact/r3/m3_readers.py for the standalone replay. The computation of
``build`` is the original's; only the imports, the file paths, and the data layer differ. The original
checked its numbers against the saved r3_six_judges.json and r3/a1b_results.json; here those references
are the R3 and a1b results the same replay has just regenerated (passed in as ``saved_r3_paper`` and
``saved_a1b``), so the check ties M3 to the numbers of the R3 and a1b files this package also reproduces.
The markdown renderer of the original is not vendored.
"""
from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import json

import numpy as np  # noqa: E402

from . import metrics  # noqa: E402
from . import run_r3  # noqa: E402
from .boards import load_boards, load_folds  # noqa: E402

DATA = run_r3.DATA
KS = run_r3.KS
POST = run_r3.POST
POINTS = run_r3.POINTS
CORPORA = run_r3.CORPORA
FRONTIER = ("claudeopus55", "gpt62sol", "gemini4neon")
TOL4 = 1.1e-4


def _close4(a: float, b: float) -> bool:
    return abs(round(a, 4) - round(b, 4)) <= 1e-9


def _check_auc_entry(label: str, mine: dict, saved: dict, bad: list[str]) -> None:
    for field in ("auc", "ci_low", "ci_high"):
        if not _close4(mine[field], saved[field]):
            bad.append(f"{label}.{field}: mine={round(mine[field], 4)} vs saved={saved[field]}")


def _check_diff_entry(label: str, mine: dict, saved: dict, bad: list[str]) -> None:
    for field in ("diff", "ci_low", "ci_high"):
        if not _close4(mine[field], saved[field]):
            bad.append(f"{label}.{field}: mine={round(mine[field], 4)} vs saved={saved[field]}")


def build(saved_r3_paper: dict, saved_a1b: dict, judges: tuple = tuple(run_r3.JUDGES)) -> dict:
    """The m3_readers result (rounded to 4 decimals). ``saved_r3_paper`` and ``saved_a1b`` are the R3 and
    a1b results of ``run_r3.build`` and ``a1b.build``, rounded and read back from JSON, the references the
    original took from r3_six_judges.json and r3/a1b_results.json."""
    boards = load_boards()
    folds = load_folds()

    struct = json.loads((DATA / "strict_structural.json").read_text(encoding="utf-8"))
    r2 = {}
    with open(DATA / "r2_scores.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            r2[(r["corpus"], r["k"], r["run_key"])] = r
    r5 = {}
    with open(DATA / "r5_scores.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            r5[(r["corpus"], r["k"], r["run_key"])] = float(r["r5"])

    # the original iterates the judges in the order its command line named them
    answers_full = {name: run_r3.load_answers(run_r3.JUDGES[name], "full")[0] for name in judges}
    answers_c2 = {name: run_r3.load_answers(run_r3.JUDGES[name], "C2")[0] for name in FRONTIER}

    saved_r2c2 = json.loads((DATA / "r2_c2_results.json").read_text(encoding="utf-8"))["results"]

    results = {
        "n_boot": None,
        "seed": None,
        "notes": {
            "readers_refit_policy": (
                "No model was refitted: run_r3.py reads precomputed out-of-fold scores from "
                "g0/bridge/strict_structural.json (R0, R-dep), r2/r2_scores.jsonl (R2a, R2b), "
                "and r5/r5_scores.jsonl (R5), and computes R-repo once over the 376 SWE-Gym board runs "
                "via run_r3.repo_reader(board, fold_all). Each reader's POST out-of-fold scores are "
                "restricted to the active survivors (n_steps > k) at each prefix k."
            ),
            "c2_policy": (
                "C2 (request-only) has one score per run (k=None) and is evaluated on the active runs "
                "at each k in {4, 6, 8, 12, 16, 24, 32} and at post."
            ),
            "taubench_request_tfidf": (
                "Read from saved r3/a1b_results.json (grid.taubench.<k>.overall.auc.R2b_C2) and "
                "cross-checked to 4 decimals against r2/r2_c2_results.json."
            ),
        },
        "readers": {},
        "judges_m3": {},
        "c2": {},
        "request_tfidf": {},
        "self_check": {},
    }

    bad_judges: list[str] = []
    bad_readers: list[str] = []
    bad_c2: list[str] = []
    bad_tfidf: list[str] = []
    n_judge_checks = 0
    n_reader_checks = 0
    n_c2_checks = 0
    n_tfidf_checks = 0

    for corpus in CORPORA:
        board = boards[corpus]
        draws = metrics.board_draws(board)
        results["n_boot"] = int(draws.n_boot)
        results["seed"] = int(draws.seed)
        fold_all = folds.outer_ids(board)
        y_all = board.labels()
        repo_score, _ = run_r3.repo_reader(board, fold_all) if corpus == "swegym" else (None, None)

        reader_names = ["R0", "R-dep", "R2a", "R2b", "R5"]
        if corpus == "swegym":
            reader_names.append("R-repo")

        # Out-of-fold POST scores indexed by run_key
        post_oof = struct["corpora"][corpus]["points"][POST]["oof"]
        post_keys = list(post_oof["keys"])
        assert post_keys == [r.key_str for r in board.runs]
        post_scores_by_reader: dict[str, dict[str, float]] = {
            "R0": dict(zip(post_keys, [float(v) for v in post_oof["scores"]["R0"]])),
            "R-dep": dict(zip(post_keys, [float(v) for v in post_oof["scores"]["R-dep"]])),
            "R2a": {key: float(r2[(corpus, POST, key)]["r2a"]) for key in post_keys},
            "R2b": {key: float(r2[(corpus, POST, key)]["r2b"]) for key in post_keys},
            "R5": {key: float(r5[(corpus, POST, key)]) for key in post_keys},
        }
        if repo_score is not None:
            post_scores_by_reader["R-repo"] = {
                board.runs[i].key_str: float(repo_score[i]) for i in range(len(board))
            }

        results["readers"][corpus] = {r: {} for r in reader_names}
        for k in KS:
            idx = board.active(k)
            keys = [board.runs[i].key_str for i in idx]
            oof_k = struct["corpora"][corpus]["points"][str(k)]["oof"]
            assert list(oof_k["keys"]) == keys

            at_k_by_reader = {
                "R0": np.asarray(oof_k["scores"]["R0"], dtype=float),
                "R-dep": np.asarray(oof_k["scores"]["R-dep"], dtype=float),
                "R2a": np.array([r2[(corpus, k, key)]["r2a"] for key in keys], dtype=float),
                "R2b": np.array([r2[(corpus, k, key)]["r2b"] for key in keys], dtype=float),
                "R5": np.array([r5[(corpus, k, key)] for key in keys], dtype=float),
            }
            if repo_score is not None:
                at_k_by_reader["R-repo"] = repo_score[idx]

            for rname in reader_names:
                sc_k = at_k_by_reader[rname]
                sc_post = np.array([post_scores_by_reader[rname][key] for key in keys], dtype=float)
                pt = metrics.Point(idx, y_all[idx], fold_all[idx], {"at_k": sc_k, "post": sc_post})
                bt = metrics.bootstrap_point(draws, pt)
                entry = {
                    "n_runs": int(len(idx)),
                    "auc_at_k": run_r3.auc_entry(bt["at_k"]),
                    "auc_post_same_runs": run_r3.auc_entry(bt["post"]),
                    "change_post_minus_k": run_r3.diff_entry(metrics.difference(bt["post"], bt["at_k"])),
                }
                results["readers"][corpus][rname][str(k)] = entry

                # Self-check auc_at_k against saved points[k]["auc"]
                saved_pt_auc = saved_r3_paper[corpus]["points"][str(k)]["auc"][rname]
                _check_auc_entry(f"{corpus}/{rname}/k={k}/at_k", entry["auc_at_k"], saved_pt_auc, bad_readers)
                n_reader_checks += 1

        # Judges M3 reproduction and check
        results["judges_m3"][corpus] = {}
        for jname, full_scores in answers_full.items():
            results["judges_m3"][corpus][jname] = {}
            for k in KS:
                idx = board.active(k)
                keys = [board.runs[i].key_str for i in idx]
                a = [full_scores.get((corpus, k, key)) for key in keys]
                b = [full_scores.get((corpus, POST, key)) for key in keys]
                if any(v is None for v in a) or any(v is None for v in b):
                    raise SystemExit(f"Missing judge full scores for {corpus}/{jname}/k={k}")
                pt = metrics.Point(
                    idx,
                    y_all[idx],
                    fold_all[idx],
                    {"at_k": np.array(a, dtype=float), "post": np.array(b, dtype=float)},
                )
                bt = metrics.bootstrap_point(draws, pt)
                entry = {
                    "n_runs": int(len(idx)),
                    "auc_at_k": run_r3.auc_entry(bt["at_k"]),
                    "auc_post_same_runs": run_r3.auc_entry(bt["post"]),
                    "change_post_minus_k": run_r3.diff_entry(metrics.difference(bt["post"], bt["at_k"])),
                }
                results["judges_m3"][corpus][jname][str(k)] = entry

                saved_m3 = saved_r3_paper[corpus]["m3"][jname][str(k)]
                saved_pt = saved_r3_paper[corpus]["points"][str(k)]["auc"][jname]
                if entry["n_runs"] != saved_m3["n_runs"]:
                    bad_judges.append(f"{corpus}/{jname}/k={k}.n_runs: {entry['n_runs']} vs {saved_m3['n_runs']}")
                _check_auc_entry(f"{corpus}/{jname}/k={k}/m3.at_k", entry["auc_at_k"], saved_m3["auc_at_k"], bad_judges)
                _check_auc_entry(f"{corpus}/{jname}/k={k}/points.at_k", entry["auc_at_k"], saved_pt, bad_judges)
                _check_auc_entry(
                    f"{corpus}/{jname}/k={k}/m3.post",
                    entry["auc_post_same_runs"],
                    saved_m3["auc_post_same_runs"],
                    bad_judges,
                )
                _check_diff_entry(
                    f"{corpus}/{jname}/k={k}/m3.diff",
                    entry["change_post_minus_k"],
                    saved_m3["change_post_minus_k"],
                    bad_judges,
                )
                n_judge_checks += 4

        # C2 for frontier judges across every k where C2 answers exist
        results["c2"][corpus] = {j: {} for j in FRONTIER}
        for jname in FRONTIER:
            c2_scores = answers_c2[jname]
            for p in POINTS:
                idx = np.arange(len(board), dtype=np.int64) if p == POST else board.active(int(p))
                keys = [board.runs[i].key_str for i in idx]
                vals = [c2_scores.get((corpus, None, key)) for key in keys]
                if any(v is None for v in vals):
                    continue
                pt = metrics.Point(idx, y_all[idx], fold_all[idx], {"C2": np.array(vals, dtype=float)})
                bt = metrics.bootstrap_point(draws, pt)
                entry = {"n_runs": int(len(idx)), "auc": run_r3.auc_entry(bt["C2"])}
                results["c2"][corpus][jname][str(p)] = entry

                saved_c2 = saved_a1b["grid"][corpus][str(p)]["overall"]["auc"][f"{jname}:C2"]
                _check_auc_entry(f"{corpus}/{jname}:C2/k={p}", entry["auc"], saved_c2, bad_c2)
                n_c2_checks += 1

    # tau-bench request-only TF-IDF (read from saved r3/a1b_results.json, verified against r2/r2_c2_results.json)
    results["request_tfidf"]["taubench"] = {}
    for p in POINTS:
        a1b_pt = saved_a1b["grid"]["taubench"][str(p)]
        r2c2_pt = saved_r2c2["taubench"]["points"][str(p)]
        a1b_auc = a1b_pt["overall"]["auc"]["R2b_C2"]
        r2c2_auc = r2c2_pt["auc"]["R2b_C2"]
        if a1b_pt["n_runs"] != r2c2_pt["n_runs"]:
            bad_tfidf.append(f"taubench/R2b_C2/k={p}.n_runs: {a1b_pt['n_runs']} vs {r2c2_pt['n_runs']}")
        _check_auc_entry(f"taubench/R2b_C2/k={p}", a1b_auc, r2c2_auc, bad_tfidf)
        n_tfidf_checks += 1
        results["request_tfidf"]["taubench"][str(p)] = {
            "n_runs": int(a1b_pt["n_runs"]),
            "auc": a1b_auc,
            "source": "r3/a1b_results.json (verified against r2/r2_c2_results.json)",
        }

    results["self_check"] = {
        "judges_m3_checks": n_judge_checks,
        "judges_m3_mismatches": bad_judges,
        "readers_at_k_checks": n_reader_checks,
        "readers_at_k_mismatches": bad_readers,
        "c2_checks": n_c2_checks,
        "c2_mismatches": bad_c2,
        "tfidf_checks": n_tfidf_checks,
        "tfidf_mismatches": bad_tfidf,
    }

    if bad_judges:
        raise SystemExit(f"Judges M3 reproduction failed ({len(bad_judges)} mismatches): {bad_judges[:5]}")
    if bad_readers:
        raise SystemExit(f"Readers auc_at_k mismatch ({len(bad_readers)} mismatches): {bad_readers[:5]}")
    if bad_c2:
        raise SystemExit(f"C2 mismatch ({len(bad_c2)} mismatches): {bad_c2[:5]}")
    if bad_tfidf:
        raise SystemExit(f"TF-IDF C2 mismatch ({len(bad_tfidf)} mismatches): {bad_tfidf[:5]}")

    return run_r3.rnd(results, 4)
