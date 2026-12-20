"""Score the Who&When localization board with every all-at-once judge on one roster.

The board's eleven cached judges and five further models (claude-opus-5, gpt-6-astra, gpt-5.6-sol,
llama-3-70b, llama-3.1-70b) answer the same 126 failed runs under the same all-at-once protocol,
so they form one board of sixteen judges.

Entry rule. claude-opus-5 and gpt-6-astra each enter with the mean of their two NAIRR gateway runs
(they also have one subscription-CLI run each, which does not enter). gpt-5.5, claude-opus-4.8, and
gpt-5.4 enter with the cached run also scored under step-by-step and binary-search, so the protocol
comparisons read the same run; the cached channel is documented only for gpt-5.5 (Codex subscription
CLI). Every other model has one run.

Outputs one JSON record with per-judge metrics, the 28-pair Top-1 family over the top eight of the
merged board, every individual run, and step-level agreement between runs. The 28 comparisons use
exact McNemar for two single-run entrants and an exact two-sided sign test on per-trace differences
when either entrant averages two runs; intervals use a paired percentile bootstrap over traces, and
Holm adjustment covers the 28 tests (the same helpers and seeds as tools/statistical_tests.py).

Usage:
    python tools/merge_judge_board.py --out <path.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from itertools import combinations

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import statistical_tests as st  # noqa: E402
from score_judge_addendum import ADDENDUM_DIR, addendum_predictions, generation_channel  # noqa: E402

BOARD_CACHED = (
    "gpt-5.5", "claude-opus-4.8", "gpt-5.4", "deepseek-r1", "gemini",
    "qwen3-32b", "gpt-oss-20b", "llama-3.3-70b", "gemma-3-12b",
    "mistral-small", "nova-micro",
)
# Model -> the runs that enter the board (cached runs are named by the model itself).
BOARD_RUNS = {m: (m,) for m in BOARD_CACHED}
BOARD_RUNS.update({
    "claude-opus-5": ("claude-opus-5-gw", "claude-opus-5-gw2"),
    "gpt-6-astra": ("gpt-6-astra-gw", "gpt-6-astra-gw2"),
    "gpt-5.6-sol": ("gpt-5.6-sol",),
    "llama-3-70b": ("llama-3-70b",),
    "llama-3.1-70b": ("llama-3.1-70b",),
})
# Runs that do not enter the board, by model.
OTHER_RUNS = {
    "claude-opus-5": ("claude-opus-5",), "gpt-6-astra": ("gpt-6-astra",),
    "gpt-5.5": ("gpt-5.5-gw",), "claude-opus-4.8": ("claude-opus-4.8-gw",), "gpt-5.4": ("gpt-5.4-gw",),
}
# Pairs of runs whose top-ranked steps are compared.
STEP_PAIRS = (
    ("claude-opus-5-gw", "claude-opus-5-gw2", "same channel"),
    ("gpt-6-astra-gw", "gpt-6-astra-gw2", "same channel"),
    ("claude-opus-5-gw", "claude-opus-5", "other channel"),
    ("gpt-6-astra-gw", "gpt-6-astra", "other channel"),
    ("gpt-5.5", "gpt-5.5-gw", "other channel"),
    ("claude-opus-4.8", "claude-opus-4.8-gw", "cached channel unknown"),
    ("gpt-5.4", "gpt-5.4-gw", "cached channel unknown"),
)
FAMILY = "localization_band_top1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    args = parser.parse_args()

    from catchbench import _reuse  # noqa: F401
    from catchbench.llm_judge import (
        _is_empty_prediction, _run_rank_rows, _score_vector, load_cache, load_judge_runs, run_key,
    )
    from catchbench.post import PostLocalization

    task = PostLocalization()
    task.setup()
    runs = load_judge_runs()

    def metrics(preds: dict) -> np.ndarray:
        # Per-run rows as the board scores them: an empty prediction scores 0 on every metric.
        chunks = [_score_vector(preds[run_key(run)], len(run["steps"])) for run in runs]
        empty = [_is_empty_prediction(preds[run_key(run)]) for run in runs]
        return _run_rank_rows(chunks, empty, task.groups, task.mistake_row)

    def top_step(preds: dict) -> list[int]:
        return [int(np.argsort(-_score_vector(preds[run_key(r)], len(r["steps"])), kind="stable")[0])
                for r in runs]

    per_run: dict[str, np.ndarray] = {}
    tops: dict[str, list[int]] = {}
    channel: dict[str, str] = {}
    for label in BOARD_CACHED:
        preds = load_cache("all_at_once", label)["predictions"]
        per_run[label], tops[label] = metrics(preds), top_step(preds)
        channel[label] = generation_channel(label, "published")
    addendum = sorted({r for rs in BOARD_RUNS.values() for r in rs} - set(BOARD_CACHED)
                      | {r for rs in OTHER_RUNS.values() for r in rs})
    for label in addendum:
        preds = addendum_predictions(ADDENDUM_DIR / ("whoandwhen__all_at_once__%s.json" % label))
        per_run[label], tops[label] = metrics(preds), top_step(preds)
        channel[label] = generation_channel(label, "addendum")

    # entries[model]: (n_runs, 126, 3), as statistical_tests stores a multi-seed entrant.
    entries = {m: np.stack([per_run[r] for r in rs]) for m, rs in BOARD_RUNS.items()}
    order = list(BOARD_CACHED) + [m for m in BOARD_RUNS if m not in BOARD_CACHED]
    board = sorted(order, key=lambda m: -round(float(entries[m][:, :, 0].mean()), 9))
    band = board[:8]

    def claim(a: str, b: str, source: dict) -> dict:
        # Mirrors binary_claim in tools/statistical_tests.py (_localization_claims), except for the
        # test when an entrant averages runs. binary_claim reads a majority vote (mean > 0.5), which
        # with two runs counts a one-to-one split as a miss while the point estimate counts it as half
        # a hit. For such pairs the test is the exact two-sided sign test on the per-trace differences
        # of run-averaged Top-1, which for single-run pairs is exactly the conditional McNemar test.
        a_rows, b_rows = source[a][:, :, 0], source[b][:, :, 0]
        diff = a_rows.mean(axis=0) - b_rows.mean(axis=0)
        if len(a_rows) == 1 and len(b_rows) == 1:
            test = st.exact_mcnemar(a_rows[0] > 0.5, b_rows[0] > 0.5)
            test_name = "exact conditional McNemar on majority-vote binary outcomes"
            statistic = {k: test[k] for k in ("b10", "b01", "discordant")}
        else:
            pos, neg = int(np.sum(diff > 1e-12)), int(np.sum(diff < -1e-12))
            p_sign = 1.0 if pos + neg == 0 else float(st.stats.binomtest(pos, pos + neg, 0.5).pvalue)
            test = {"p": p_sign}
            test_name = "exact two-sided sign test on per-trace differences of run-averaged Top-1"
            statistic = {"positive": pos, "negative": neg, "nonzero": pos + neg}
        cid = f"loc.band.{a}.vs.{b}"
        interval = st._paired_mean_interval(diff, args.bootstrap, st._rng_for(cid, args.seed))
        axes = {"run_sampling": {"axis": "paired runs", "n": len(diff),
                                 "statistic": "mean seed-averaged per-run metric difference"}}
        n_seed = max(len(a_rows), len(b_rows))
        if n_seed > 1:
            seed_diffs = [float(a_rows[i % len(a_rows)].mean() - b_rows[i % len(b_rows)].mean())
                          for i in range(n_seed)]
            axes["cv_or_initialization_seed"] = st._axis_summary(
                seed_diffs, "repeated judge run", "per-run board-metric difference")
        return st._base_claim(
            cid, FAMILY, f"{a} vs {b}", "top1", a, b,
            float(a_rows.mean()), float(b_rows.mean()), interval, "paired percentile bootstrap",
            test_name, statistic, test["p"],
            "does_not_separate", 1, axes,
        )

    # Reproduction check on the record's eleven-judge band before computing the merged one.
    record = json.loads((ROOT / "tools" / "statistical_tests_results.json").read_text())
    old = [c for c in record["claims"] if c["family"] == FAMILY]
    single = {m: per_run[m][None] for m in BOARD_CACHED}
    checked = 0
    for c in old:
        a, b = c["estimate"]["a_name"], c["estimate"]["b_name"]
        if a not in single or b not in single:
            continue  # the record already holds a merged family
        mine = claim(a, b, single)
        for key in ("low", "high"):
            if abs(mine["interval"][key] - c["interval"][key]) > 1e-12:
                raise SystemExit(f"reproduction failed on {c['id']} {key}")
        if abs(mine["test"]["p_raw"] - c["test"]["p_raw"]) > 1e-12:
            raise SystemExit(f"reproduction failed on {c['id']} p_raw")
        checked += 1
    print(f"reproduced {checked} recorded band claims exactly")

    claims = [claim(a, b, entries) for a, b in combinations(band, 2)]
    adjusted = st.holm_adjust([c["test"]["p_raw"] for c in claims])
    for c, p in zip(claims, adjusted):
        c["test"]["p_adjusted_holm"] = p
        c["verdict"] = "does_not_separate" if p >= st.ALPHA else (
            "separates_as_stated" if c["estimate"]["difference_a_minus_b"] > 0
            else "separates_opposite_to_statement")
        c["matches_stated_claim"] = c["verdict"] == c["expected_verdict"]
        c["one_line_verdict"] = f"{c['label']}: {c['verdict'].replace('_', ' ')} (Holm p={p:.6g})."

    def model_row(m: str) -> dict:
        e = entries[m]
        return {"label": m, "runs": list(BOARD_RUNS[m]),
                "channel": channel[BOARD_RUNS[m][0]], "n_runs": int(e.shape[0]),
                "top1": float(e[:, :, 0].mean()), "top3": float(e[:, :, 1].mean()),
                "mrr": float(e[:, :, 2].mean()),
                "top1_hits_per_run": [int(x) for x in e[:, :, 0].sum(axis=1)]}

    def run_row(model: str, r: str, on_board: bool) -> dict:
        e = per_run[r]
        return {"model": model, "run": r, "channel": channel[r], "on_board": on_board,
                "top1": float(e[:, 0].mean()), "top3": float(e[:, 1].mean()), "mrr": float(e[:, 2].mean())}

    run_table = []
    for m in ("claude-opus-5", "gpt-6-astra", "gpt-5.5", "claude-opus-4.8", "gpt-5.4"):
        run_table += [run_row(m, r, True) for r in BOARD_RUNS[m]]
        run_table += [run_row(m, r, False) for r in OTHER_RUNS[m]]
    step_pairs = [{"a": a, "b": b, "kind": kind,
                   "differs": int(sum(x != y for x, y in zip(tops[a], tops[b])))}
                  for a, b, kind in STEP_PAIRS]
    out = {
        "n_runs": len(runs),
        "board": [model_row(m) for m in board],
        "band": band,
        "band_claims": claims,
        "runs": run_table,
        "step_pairs": step_pairs,
        "settings": {"seed": args.seed, "bootstrap": args.bootstrap, "alpha": st.ALPHA,
                     "rule": "claude-opus-5 and gpt-6-astra enter with the mean of their two gateway runs; "
                             "gpt-5.5, claude-opus-4.8, and gpt-5.4 enter with the cached run also scored under "
                             "both alternative protocols; the cached channel is documented only for gpt-5.5"},
    }
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    for r in out["board"]:
        print(f"{r['label']:16s} {r['channel']:16s} runs={r['n_runs']} top1={r['top1']:.3f} "
              f"{r['top1_hits_per_run']} top3={r['top3']:.3f} mrr={r['mrr']:.3f}")
    print("band:", band)
    for c in claims[:7]:
        print(f"{c['label']:34s} {c['estimate']['difference_a_minus_b']:+.3f} "
              f"[{c['interval']['low']:+.3f}, {c['interval']['high']:+.3f}] holm={c['test']['p_adjusted_holm']:.3g}")
    print("min Holm p over the 28 pairs:", min(c["test"]["p_adjusted_holm"] for c in claims))
    for r in run_table:
        print(f"run {r['model']:16s} {r['run']:20s} {r['channel']:16s} board={r['on_board']} "
              f"top1={r['top1']:.3f} top3={r['top3']:.3f}")
    for s in step_pairs:
        print(f"steps {s['a']} vs {s['b']} ({s['kind']}): differ on {s['differs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
