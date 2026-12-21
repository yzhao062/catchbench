"""E2 trivial readers on AgentRewardBench (GPT-4o-mini Neither, success judgment).

Verifies from the released McGill-NLP/agent-reward-bench code and Hugging Face dataset:
1. What the judge receives in the "neither" configuration (`gpt-4o-mini-noscreen-noaxtree`).
2. Which items Table 2's row (60.7 / 73.9 / 66.7) was evaluated on (`test`, n=1,106).
3. Fits the length spline on `dev` (n=195 labeled primary runs), selects the F1-maximizing
   threshold on `dev`, and scores the length spline, majority-class floor, and
   constant-positive floor on `test` (n=1,106).

Writes `arb_results.json` and `arb_summary.csv` in OUT. Reads the agent-reward-bench repository at commit
``05899fcfe52c925978944a23920373b7a9c63740`` from ``$CATCHBENCH_UPSTREAM/agent-reward-bench`` and the dataset at
revision ``b6d17e646009d6cb63d5dd7be78807b680693f61`` from ``$CATCHBENCH_UPSTREAM/agent-reward-bench-data``
(``python -m paper.published.fetch`` places both there).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("CATCHBENCH_UPSTREAM", HERE / "upstream"))
OUT_DIR = Path(os.environ.get("CATCHBENCH_PUBLISHED_OUT", HERE / "results"))
REPO_DIR = UPSTREAM / "agent-reward-bench"
HF_DIR = UPSTREAM / "agent-reward-bench-data"
ARB_REVISION = "b6d17e646009d6cb63d5dd7be78807b680693f61"

sys.path.insert(0, str(REPO_DIR))
import agent_reward_bench.eval.metrics as arb_metrics  # noqa: E402
from agent_reward_bench.judge import defaults as judge_defaults  # noqa: E402
from agent_reward_bench.judge import get_response_msg, parse_judgment  # noqa: E402
from agent_reward_bench.judge.utils import (  # noqa: E402
    infer_annotator_type,
    is_unsure,
    is_valid_judgment,
    normalize_task_id,
)

JUDGE_DIR_NAME = "gpt-4o-mini-noscreen-noaxtree"
SPLINE_PARAMS = {
    "degree": 3,
    "n_knots": 5,
    "knots": "quantile",
    "include_bias": False,
    "extrapolation": "constant",
}


def ensure_hf_data() -> None:
    """Download data/ CSVs and gpt-4o-mini-noscreen-noaxtree judgments if missing."""
    ann_path = HF_DIR / "data" / "annotations.csv"
    judg_root = HF_DIR / "judgments"
    if ann_path.exists() and judg_root.exists() and any(judg_root.rglob("*.json")):
        return
    snapshot_download(
        "McGill-NLP/agent-reward-bench",
        repo_type="dataset",
        revision=ARB_REVISION,
        local_dir=str(HF_DIR),
        allow_patterns=["data/**", f"judgments/*/*/{JUDGE_DIR_NAME}/**"],
    )


def exact_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute confusion counts and both exact and repo-rounded P/R/F1/Acc."""
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    p_exact = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r_exact = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_exact = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    acc_exact = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    yt_list, yp_list = y_true.tolist(), y_pred.tolist()
    return {
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "neg": int((y_true == 0).sum()),
        "pred_pos": int(y_pred.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision_pct": arb_metrics.precision(yt_list, yp_list, ndigits=1, percentage=True),
        "recall_pct": arb_metrics.recall(yt_list, yp_list, ndigits=1, percentage=True),
        "f1_pct": arb_metrics.f1(yt_list, yp_list, ndigits=1, percentage=True),
        "accuracy_pct": arb_metrics.accuracy(yt_list, yp_list, ndigits=1, percentage=True),
        "precision_exact": round(p_exact * 100.0, 4),
        "recall_exact": round(r_exact * 100.0, 4),
        "f1_exact": round(f1_exact * 100.0, 4),
        "accuracy_exact": round(acc_exact * 100.0, 4),
    }


def find_f1_maximizing_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Select threshold on training scores maximizing exact training F1."""
    uniq = np.unique(scores)
    best_f1 = -1.0
    best_ties: list[float] = []
    for thr in uniq:
        pred = (scores >= thr).astype(int)
        tp = int(((y_true == 1) & (pred == 1)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        fn = int(((y_true == 1) & (pred == 0)).sum())
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_ties = [float(thr)]
        elif abs(f1 - best_f1) <= 1e-12:
            best_ties.append(float(thr))
    chosen = best_ties[len(best_ties) // 2]
    return {
        "threshold": chosen,
        "train_max_f1_exact_pct": round(best_f1 * 100.0, 4),
        "n_tied_thresholds": len(best_ties),
    }


def load_records() -> tuple[list[dict], dict]:
    """Load primary annotation records joined with splits and neither-judge JSONs."""
    with open(HF_DIR / "data" / "splits.csv", encoding="utf-8") as f:
        splits = {row["task_id"]: row["split"] for row in csv.DictReader(f)}
    with open(HF_DIR / "data" / "annotations.csv", encoding="utf-8") as f:
        annotations = list(csv.DictReader(f))

    existing_annotations: set[tuple[str, str, str]] = set()
    records: list[dict] = []
    format_checks = {
        "total_primary": 0,
        "unsure_dev": 0,
        "unsure_test": 0,
        "sys_prompt_matches_default": 0,
        "final_msg_matches_default": 0,
        "user_parts_exact_3": 0,
        "regular_equals_pruned": 0,
        "judge_args_both_false": 0,
        "invalid_responses": 0,
    }

    for ann in annotations:
        annotator_type = infer_annotator_type(ann, existing_annotations)
        if annotator_type != "primary":
            continue
        format_checks["total_primary"] += 1
        split = splits[normalize_task_id(ann["task_id"])]
        if is_unsure(ann["trajectory_success"]):
            format_checks[f"unsure_{split}"] += 1

        jpath = (
            HF_DIR
            / "judgments"
            / ann["benchmark"]
            / ann["model_name"]
            / JUDGE_DIR_NAME
            / f"{ann['task_id']}.json"
        )
        with open(jpath, encoding="utf-8") as f:
            j = json.load(f)

        reg = j["chat_messages"]["regular"]
        if reg == j["chat_messages"]["pruned"]:
            format_checks["regular_equals_pruned"] += 1
        if j.get("judge_args") == {"use_screenshot": False, "use_axtree": False}:
            format_checks["judge_args_both_false"] += 1
        if reg[0]["content"] == judge_defaults.SYSTEM_PROMPT:
            format_checks["sys_prompt_matches_default"] += 1
        if len(reg[1]["content"]) == 3:
            format_checks["user_parts_exact_3"] += 1
            if reg[1]["content"][2]["text"] == judge_defaults.FINAL_MSG:
                format_checks["final_msg_matches_default"] += 1

        if not is_valid_judgment(j):
            format_checks["invalid_responses"] += 1
            judge_success = 0
        else:
            parsed = parse_judgment(get_response_msg(j["response"]))
            judge_success = arb_metrics.numerize(parsed["trajectory_success"], warn_if_none=False)

        human_label = (
            None
            if is_unsure(ann["trajectory_success"])
            else arb_metrics.numerize(ann["trajectory_success"], raise_if_none=True)
        )
        full_char_len = len(reg[0]["content"]) + sum(len(p["text"]) for p in reg[1]["content"])
        goal_actions_char_len = len(reg[1]["content"][0]["text"]) + len(reg[1]["content"][1]["text"])
        prompt_tokens = int(j["response"]["usage"]["prompt_tokens"])

        records.append(
            {
                "benchmark": ann["benchmark"],
                "model_name": ann["model_name"],
                "task_id": ann["task_id"],
                "split": split,
                "human_label": human_label,
                "judge_pred": int(judge_success),
                "full_char_len": int(full_char_len),
                "goal_actions_char_len": int(goal_actions_char_len),
                "prompt_tokens": prompt_tokens,
            }
        )

    return records, format_checks


def fit_and_score_spline(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    *,
    balanced: bool = True,
) -> dict:
    """Fit CatchBench length spline on train and evaluate on eval."""
    if balanced:
        logreg = LogisticRegression(solver="liblinear", class_weight="balanced")
    else:
        logreg = LogisticRegression(solver="lbfgs")
    pipe = make_pipeline(
        SplineTransformer(**SPLINE_PARAMS),
        StandardScaler(),
        logreg,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pipe.fit(train_x, train_y)
        train_prob = pipe.predict_proba(train_x)[:, 1]
        eval_prob = pipe.predict_proba(eval_x)[:, 1]

    thr_info = find_f1_maximizing_threshold(train_y, train_prob)
    thr = thr_info["threshold"]
    eval_pred = (eval_prob >= thr).astype(int)
    res = exact_metrics(eval_y, eval_pred)
    res["roc_auc"] = round(float(roc_auc_score(eval_y, eval_prob)), 4)
    res["threshold_selection"] = thr_info
    res["train_max_len_pred_pos"] = int(train_x[train_prob >= thr].max()) if np.any(train_prob >= thr) else None
    res["eval_max_len_pred_pos"] = int(eval_x[eval_pred == 1].max()) if np.any(eval_pred == 1) else None
    res["eval_min_len_pred_neg"] = int(eval_x[eval_pred == 0].min()) if np.any(eval_pred == 0) else None
    return res


def main() -> None:
    ensure_hf_data()
    records, format_checks = load_records()

    split_records = {}
    for name, allowed in [("dev", {"dev"}), ("test", {"test"}), ("all", {"dev", "test"})]:
        recs = [r for r in records if r["split"] in allowed and r["human_label"] is not None]
        y_true = np.array([r["human_label"] for r in recs], dtype=int)
        y_judge = np.array([r["judge_pred"] for r in recs], dtype=int)
        split_records[name] = {
            "records": recs,
            "y_true": y_true,
            "judge_metrics": exact_metrics(y_true, y_judge),
        }

    dev_recs = split_records["dev"]["records"]
    test_recs = split_records["test"]["records"]
    dev_y = split_records["dev"]["y_true"]
    test_y = split_records["test"]["y_true"]

    # Confirm dev and test normalized task IDs are strictly disjoint
    dev_tids = {normalize_task_id(r["task_id"]) for r in dev_recs}
    test_tids = {normalize_task_id(r["task_id"]) for r in test_recs}
    overlap = sorted(dev_tids & test_tids)
    assert len(overlap) == 0, f"Unexpected dev/test overlap: {overlap}"

    dev_X_full = np.array([r["full_char_len"] for r in dev_recs], dtype=float).reshape(-1, 1)
    test_X_full = np.array([r["full_char_len"] for r in test_recs], dtype=float).reshape(-1, 1)
    dev_X_ga = np.array([r["goal_actions_char_len"] for r in dev_recs], dtype=float).reshape(-1, 1)
    test_X_ga = np.array([r["goal_actions_char_len"] for r in test_recs], dtype=float).reshape(-1, 1)
    dev_X_tok = np.array([r["prompt_tokens"] for r in dev_recs], dtype=float).reshape(-1, 1)
    test_X_tok = np.array([r["prompt_tokens"] for r in test_recs], dtype=float).reshape(-1, 1)

    spline_full = fit_and_score_spline(dev_X_full, dev_y, test_X_full, test_y, balanced=True)
    spline_ga = fit_and_score_spline(dev_X_ga, dev_y, test_X_ga, test_y, balanced=True)
    spline_unweighted = fit_and_score_spline(dev_X_full, dev_y, test_X_full, test_y, balanced=False)
    spline_tok = fit_and_score_spline(dev_X_tok, dev_y, test_X_tok, test_y, balanced=True)

    # Majority-class floor fit on dev (majority class in dev is 0: 135 vs 60)
    dev_maj_class = Counter(dev_y.tolist()).most_common(1)[0][0]
    maj_pred = np.full_like(test_y, dev_maj_class)
    majority_floor = exact_metrics(test_y, maj_pred)
    majority_floor["dev_majority_class"] = int(dev_maj_class)

    # Constant-positive floor
    const_pos_floor = exact_metrics(test_y, np.ones_like(test_y))

    output = {
        "benchmark": "AgentRewardBench",
        "dataset_repo": "McGill-NLP/agent-reward-bench",
        "judge_config": {
            "args_key": "gpt-4o-mini-none",
            "hf_dir_name": JUDGE_DIR_NAME,
            "table2_label": "GPT-4o Mini (Neither)",
            "model_name": "gpt-4o-mini-2024-07-18",
            "use_screenshot": False,
            "use_axtree": False,
        },
        "format_checks_over_1302_primary_files": format_checks,
        "split_verification": {
            "dev_n_total": 196,
            "dev_n_scored": len(dev_recs),
            "test_n_scored": len(test_recs),
            "dev_test_task_id_overlap": len(overlap),
            "published_judge_scores_by_split": {
                sp: split_records[sp]["judge_metrics"] for sp in ("test", "dev", "all")
            },
            "confirmed_table2_split": "test",
        },
        "spline_spec": {
            **SPLINE_PARAMS,
            "scaler": "StandardScaler",
            "classifier": "LogisticRegression(solver='liblinear', class_weight='balanced')",
            "threshold_rule": "F1-maximizing threshold on dev",
            "fit_split": "dev",
            "eval_split": "test",
        },
        "test_comparison": {
            "published_gpt4o_mini_neither": split_records["test"]["judge_metrics"],
            "length_spline_input_chars": spline_full,
            "majority_class_floor": majority_floor,
            "constant_positive_floor": const_pos_floor,
        },
        "sensitivity_checks": {
            "length_spline_goal_actions_chars": spline_ga,
            "length_spline_unweighted_lbfgs": spline_unweighted,
            "length_spline_prompt_tokens": spline_tok,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "arb_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    rows = [
        ("GPT-4o Mini (Neither) [published]", split_records["test"]["judge_metrics"]),
        ("Length spline (input chars, dev->test)", spline_full),
        ("Constant-positive floor", const_pos_floor),
        ("Majority-class floor", majority_floor),
    ]
    with open(OUT_DIR / "arb_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "reader",
                "n",
                "pos",
                "pred_pos",
                "precision_pct",
                "recall_pct",
                "f1_pct",
                "accuracy_pct",
            ],
        )
        writer.writeheader()
        for name, m in rows:
            writer.writerow(
                {
                    "reader": name,
                    "n": m["n"],
                    "pos": m["pos"],
                    "pred_pos": m["pred_pos"],
                    "precision_pct": m["precision_pct"],
                    "recall_pct": m["recall_pct"],
                    "f1_pct": m["f1_pct"],
                    "accuracy_pct": m["accuracy_pct"],
                }
            )

    print("AgentRewardBench E2 comparison on test (n=1,106, pos=295):")
    for name, m in rows:
        print(
            f"  {name:38s} | P={m['precision_pct']:5.1f}  R={m['recall_pct']:5.1f}  "
            f"F1={m['f1_pct']:5.1f}  Acc={m['accuracy_pct']:5.1f}  (pred_pos={m['pred_pos']})"
        )


if __name__ == "__main__":
    main()
