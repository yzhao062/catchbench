#!/usr/bin/env python3
"""Generate LaTeX table body for AgentRewardBench: all 15 published judges + length spline."""
from __future__ import annotations

import csv
import json
import os
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

os.environ.setdefault("PYTHONBREAKPOINT", "0")

from paper import metrics
from paper.metrics import SEED
from paper.published import arb  # puts the upstream repository on sys.path

OUT_DIR = arb.OUT_DIR
import agent_reward_bench.eval.metrics as arb_metrics  # noqa: E402
from agent_reward_bench.judge import (  # noqa: E402
    get_response_msg,
    parse_aer_judgment,
    parse_judgment,
    parse_nnetnav_judgment,
)
from agent_reward_bench.judge.utils import (  # noqa: E402
    get_judges,
    infer_annotator_type,
    is_unsure,
    is_valid_judgment,
    normalize_task_id,
)

# Display metadata: (model_label, screenshot_yes_no, axtree_yes_no)
VARIANT_META = {
    "gpt-4o-noscreen": ("GPT-4o (\\texttt{gpt-4o-2024-11-20})", "No", "Yes"),
    "qwen-2.5-vl-noscreen": ("Qwen2.5-VL-72B", "No", "Yes"),
    "claude-3.7-sonnet-noscreen": ("Claude 3.7 Sonnet\\textsuperscript{\\dag}", "No", "Yes"),
    "qwen-2.5-vl-noaxtree": ("Qwen2.5-VL-72B", "Yes", "No"),
    "gpt-4o-noaxtree": ("GPT-4o (\\texttt{gpt-4o-2024-11-20})", "Yes", "No"),
    "llama-3.3-70b-noscreen": ("Llama-3.3-70B", "No", "Yes"),
    "claude-3.7-sonnet-noaxtree": ("Claude 3.7 Sonnet", "Yes", "No"),
    "gpt-4o-mini-noscreen": ("GPT-4o-mini (\\texttt{gpt-4o-mini-2024-07-18})", "No", "Yes"),
    "gpt-4o-mini-noaxtree": ("GPT-4o-mini (\\texttt{gpt-4o-mini-2024-07-18})", "Yes", "No"),
    "gpt-4o-mini": ("GPT-4o-mini (\\texttt{gpt-4o-mini-2024-07-18})", "Yes", "Yes"),
    "aer": ("AER-C (GPT-4o)", "No", "No"),
    "aerv": ("AER-V (GPT-4o)", "Yes", "No"),
    "functional": ("Rule-based (\\texttt{cum\\_reward > 0.5})", "No", "No"),
    "gpt-4o-mini-noscreen-noaxtree": ("GPT-4o-mini (\\texttt{gpt-4o-mini-2024-07-18})", "No", "No"),
    "nnetnav": ("NNetNav (Llama-3.3-70B)", "No", "No"),
}


def boot_prf(draws: metrics.BootDraws, idx: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, metrics.PointBoot]:
    w = draws.run_weights(idx).astype(np.float64)
    yt = y_true.astype(int)
    yp = y_pred.astype(int)
    is_tp = ((yt == 1) & (yp == 1)).astype(np.float64)
    is_fp = ((yt == 0) & (yp == 1)).astype(np.float64)
    is_fn = ((yt == 1) & (yp != 1)).astype(np.float64)
    with np.errstate(all="ignore"):
        tp = w @ is_tp
        fp = w @ is_fp
        fn = w @ is_fn
        p_d = np.where((tp + fp) > 0, tp / (tp + fp), np.nan)
        r_d = np.where((tp + fn) > 0, tp / (tp + fn), np.nan)
        f1_d = np.where((2 * tp + fp + fn) > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    tp0, fp0, fn0 = int(is_tp.sum()), int(is_fp.sum()), int(is_fn.sum())
    return {
        "precision": metrics.PointBoot(tp0 / (tp0 + fp0), p_d, len(yt)),
        "recall": metrics.PointBoot(tp0 / (tp0 + fn0), r_d, len(yt)),
        "f1": metrics.PointBoot((2 * tp0) / (2 * tp0 + fp0 + fn0), f1_d, len(yt)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(arb.HF_DIR / "data" / "splits.csv", encoding="utf-8") as f:
        splits = {r["task_id"]: r["split"] for r in csv.DictReader(f)}
    with open(arb.HF_DIR / "data" / "annotations.csv", encoding="utf-8") as f:
        anns = list(csv.DictReader(f))

    existing: set[tuple[str, str, str]] = set()
    test_meta = []
    for ann in anns:
        if infer_annotator_type(ann, existing) != "primary":
            continue
        if splits[normalize_task_id(ann["task_id"])] != "test":
            continue
        if is_unsure(ann["trajectory_success"]):
            continue
        test_meta.append(
            {
                "benchmark": ann["benchmark"],
                "model_name": ann["model_name"],
                "task_id": ann["task_id"],
                "human_label": arb_metrics.numerize(ann["trajectory_success"], raise_if_none=True),
            }
        )
    assert len(test_meta) == 1106
    test_y = np.array([r["human_label"] for r in test_meta], dtype=int)

    # Fit length spline on dev (n=195) and verify threshold rule never touches test
    records_e2, _ = arb.load_records()
    dev_recs = [r for r in records_e2 if r["split"] == "dev" and r["human_label"] is not None]
    test_recs = [r for r in records_e2 if r["split"] == "test" and r["human_label"] is not None]
    assert [r["task_id"] for r in test_recs] == [r["task_id"] for r in test_meta]

    dev_tids = {normalize_task_id(r["task_id"]) for r in dev_recs}
    test_tids = {normalize_task_id(r["task_id"]) for r in test_recs}
    assert len(dev_tids & test_tids) == 0

    dev_X = np.array([[r["full_char_len"]] for r in dev_recs], dtype=float)
    dev_y = np.array([r["human_label"] for r in dev_recs], dtype=int)
    test_X = np.array([[r["full_char_len"]] for r in test_recs], dtype=float)

    pipe = make_pipeline(
        SplineTransformer(**arb.SPLINE_PARAMS),
        StandardScaler(),
        LogisticRegression(solver="liblinear", class_weight="balanced"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pipe.fit(dev_X, dev_y)
        dev_prob = pipe.predict_proba(dev_X)[:, 1]
        test_prob = pipe.predict_proba(test_X)[:, 1]
    thr_info = arb.find_f1_maximizing_threshold(dev_y, dev_prob)
    pred_spline = (test_prob >= thr_info["threshold"]).astype(int)

    traj_keys = [f"{r['benchmark']}|{r['model_name']}|{r['task_id']}" for r in test_meta]
    draws = metrics.BootDraws(traj_keys, [str(y) for y in test_y], n_boot=metrics.N_BOOT, seed=SEED)
    idx = np.arange(len(test_meta))
    bm_spline = boot_prf(draws, idx, test_y, pred_spline)

    rows = []
    for judge in get_judges():
        preds = []
        for r in test_meta:
            p = arb.HF_DIR / "judgments" / r["benchmark"] / r["model_name"] / judge / f"{r['task_id']}.json"
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
            cr = j["trajectory_info"]["summary_info"]["cum_reward"]
            if not is_valid_judgment(j):
                parsed = {"trajectory_success": "n/a"}
            elif judge == "functional":
                parsed = {"trajectory_success": "success" if cr > 0.5 else "failure"}
            elif judge in ("aer", "aerv"):
                parsed = parse_aer_judgment(get_response_msg(j["response"]))
            elif judge == "nnetnav":
                parsed = parse_nnetnav_judgment(get_response_msg(j["response"]))
            else:
                parsed = parse_judgment(get_response_msg(j["response"]))
            preds.append(int(arb_metrics.numerize(parsed["trajectory_success"], warn_if_none=False)))

        yp = np.array(preds, dtype=int)
        bm = boot_prf(draws, idx, test_y, yp)
        diff_f1 = metrics.difference(bm_spline["f1"], bm["f1"])
        lo, hi = diff_f1.interval(0.95)
        excludes_zero = bool((lo > 0.0) or (hi < 0.0))
        model_lbl, scr_yn, ax_yn = VARIANT_META[judge]
        rows.append(
            {
                "judge": judge,
                "model_tex": model_lbl,
                "screenshot": scr_yn,
                "axtree": ax_yn,
                "precision_pct": float(bm["precision"].point * 100.0),
                "recall_pct": float(bm["recall"].point * 100.0),
                "f1_pct": float(bm["f1"].point * 100.0),
                "diff_f1_pp": float(diff_f1.point * 100.0),
                "diff_ci_low_pp": float(lo * 100.0),
                "diff_ci_high_pp": float(hi * 100.0),
                "excludes_zero": excludes_zero,
            }
        )

    # Order judge rows descending by judge F1
    rows.sort(key=lambda r: r["f1_pct"], reverse=True)

    # Emit LaTeX table body (columns: Judge/Model & Screen & A11Y & P & R & F1 & \Delta F1 (95\% CI))
    lines = [
        "% Generated by python -m paper.published.arb_judges (n=1,106 test trajectories; 10,000 class-stratified trajectory bootstrap draws, seed=20261128)",
    ]
    for r in rows:
        star = "\\textsuperscript{*}" if r["excludes_zero"] else ""
        diff_str = (
            f"${r['diff_f1_pp']:+.1f}${star} "
            f"$[{r['diff_ci_low_pp']:+.1f}, {r['diff_ci_high_pp']:+.1f}]$"
        )
        lines.append(
            f"{r['model_tex']} & {r['screenshot']} & {r['axtree']} & "
            f"{r['precision_pct']:.1f} & {r['recall_pct']:.1f} & {r['f1_pct']:.1f} & {diff_str} \\\\"
        )

    lines.append("\\midrule")
    lines.append(
        f"Length spline (input chars; dev$\\to$test) & No & No & "
        f"{bm_spline['precision'].point * 100.0:.1f} & "
        f"{bm_spline['recall'].point * 100.0:.1f} & "
        f"{bm_spline['f1'].point * 100.0:.1f} & --- \\\\"
    )

    tex_path = OUT_DIR / "tab_arb_15_judges.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    json_out = {
        "n_test": len(test_meta),
        "pos_test": int(test_y.sum()),
        "neg_test": int((test_y == 0).sum()),
        "dev_n": len(dev_recs),
        "dev_pos": int(dev_y.sum()),
        "dev_neg": int((dev_y == 0).sum()),
        "dev_test_task_id_overlap": 0,
        "threshold_rule": {
            "rule": "F1-maximizing threshold on dev training scores only (never sees test labels)",
            **thr_info,
        },
        "bootstrap": {"draws": metrics.N_BOOT, "seed": SEED, "stratum": "human_label"},
        "length_spline": {
            "precision_pct": float(bm_spline["precision"].point * 100.0),
            "recall_pct": float(bm_spline["recall"].point * 100.0),
            "f1_pct": float(bm_spline["f1"].point * 100.0),
        },
        "rows": rows,
    }
    json_path = OUT_DIR / "arb_15_judges.json"
    json_path.write_text(json.dumps(json_out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {tex_path} and {json_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
