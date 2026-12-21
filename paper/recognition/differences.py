"""Paired differences of Table 29: each judge's recognition at the moment minus the second-step rule's, and GPT-5.5's
all-at-once Top-1 minus the rule's.

    python -m paper.recognition.differences

The second-step rule names step 1 on every run, so it recognizes the decisive step exactly when that step is step 1
(34 of the 126 runs). A judge recognizes the decisive step when its first alert falls at the prefix ending in that
step and names it (``ca_table.classify_sbs_run``). Each interval is the 2.5 and 97.5 percentiles of the mean
per-run difference over 10,000 bootstrap draws of the 126 runs (``numpy.random.default_rng(20261128)``, one
draw matrix shared by all rows). Writes ``recognition_differences.json`` to ``$CATCHBENCH_RECOGNITION_OUT``
(default ``paper/recognition/results``).
"""
from __future__ import annotations

import json
import os

import numpy as np

from catchbench.llm_judge import load_cache, load_judge_runs, run_key

from . import ca_table

SEED = 20261128
DRAWS = 10_000


def _entry(d: np.ndarray, idx: np.ndarray) -> dict:
    means = d[idx].mean(1)
    low, high = np.percentile(means, 2.5), np.percentile(means, 97.5)
    return {"diff": float(d.mean()), "low": float(low), "high": float(high),
            "excludes_zero": bool(low > 0 or high < 0)}


def main() -> None:
    runs = load_judge_runs()
    assert len(runs) == 126
    rule = np.array([float(r["mistake"] == 1) for r in runs])
    idx = np.random.default_rng(SEED).integers(0, len(runs), size=(DRAWS, len(runs)))
    out = {"n_runs": len(runs), "seed": SEED, "draws": DRAWS, "rule_recognition": float(rule.mean()),
           "at_the_moment_minus_rule": {}}
    for model in ca_table.MODELS:
        preds = load_cache("step_by_step", model)["predictions"]
        rec = np.array([float(ca_table.classify_sbs_run(i, r, preds[run_key(r)])["recognition_at_time"])
                        for i, r in enumerate(runs)])
        out["at_the_moment_minus_rule"][model] = {"recognition": float(rec.mean()), **_entry(rec - rule, idx)}
    aao = load_cache("all_at_once", "gpt-5.5")["predictions"]
    hits = np.array([float(aao[run_key(r)]["top"] == r["mistake"]) for r in runs])
    out["gpt-5.5_all_at_once_minus_rule"] = {"top1": float(hits.mean()), **_entry(hits - rule, idx)}
    path = os.path.join(ca_table.OUT_DIR, "recognition_differences.json")
    os.makedirs(ca_table.OUT_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for model, e in out["at_the_moment_minus_rule"].items():
        print(f"{model:18s} {e['diff']:+.3f} [{e['low']:+.3f}, {e['high']:+.3f}]")
    e = out["gpt-5.5_all_at_once_minus_rule"]
    print(f"gpt-5.5 all at once minus rule {e['diff']:+.3f} [{e['low']:+.3f}, {e['high']:+.3f}]")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
