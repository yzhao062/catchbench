#!/usr/bin/env python3
"""Trivial localization readers on AgentErrorBench (davide221/agenterrorbench at revision
``ac71bfa93c9743319060debb0d2278e02b00640f``): ``results/aeb_results.json`` and ``aeb_table.csv``."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

REPO_ID = "davide221/agenterrorbench"
AEB_REVISION = "ac71bfa93c9743319060debb0d2278e02b00640f"
SPLITS = ("train", "validation", "test")
ENVS = ("alfworld", "webshop", "gaia")
SEED = 20261128
N_FOLDS = 5

# Frozen R2a union pattern (case-insensitive):
#   coding: Traceback, Error, FAILED, Exception, exit code [1-9][0-9]*
#   customer service: not found, unable, denied, invalid, cannot
R2A_UNION_REGEX = re.compile(
    r"traceback|error|failed|exception|exit code [1-9][0-9]*|"
    r"not found|unable|denied|invalid|cannot",
    re.IGNORECASE,
)

# Published Table 1 (AgentDebug, arXiv:2509.25370, Sec. 4.1) Step Exact (S) %
PUBLISHED_TABLE1 = {
    "AgentDebug": {"alfworld": 35.0, "webshop": 42.0, "gaia": 58.0, "equal_avg": 45.0},
    "Direct Prompting": {"alfworld": 28.0, "webshop": 30.0, "gaia": 26.0, "equal_avg": 28.0},
    "Binary Search": {"alfworld": 20.0, "webshop": 14.0, "gaia": 22.0, "equal_avg": 18.7},
    "Brute Force": {"alfworld": 10.0, "webshop": 8.0, "gaia": 18.0, "equal_avg": 12.0},
}


def load_agenterrorbench() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download/load all three HF parquet splits and verify schema and join invariants."""
    split_frames: list[pd.DataFrame] = []
    split_counts: dict[str, int] = {}
    split_env_counts: dict[str, dict[str, int]] = {}

    for split in SPLITS:
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=AEB_REVISION,
        )
        part = pd.read_parquet(path)
        part["split"] = split
        split_counts[split] = int(len(part))
        split_env_counts[split] = {
            k: int(v) for k, v in part["task_type"].value_counts().to_dict().items()
        }
        split_frames.append(part)

    raw_df = pd.concat(split_frames, ignore_index=True)
    n_raw_rows = int(len(raw_df))
    n_unique_ids = int(raw_df["trajectory_id"].nunique())
    if n_raw_rows != n_unique_ids:
        raise ValueError(
            f"Expected unique trajectory_id across splits, got {n_raw_rows} rows vs {n_unique_ids} unique IDs"
        )

    # Canonical ordering before cross-validation splitting
    joined_df = raw_df.sort_values("trajectory_id").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    num_steps_eq_msg_len = 0
    meta_steps_eq_t = 0
    meta_env_eq_task_type = 0
    won_true_count = 0
    out_of_range_rows: list[dict[str, Any]] = []

    for _, row in joined_df.iterrows():
        ft = json.loads(row["full_trajectory"])
        messages = ft["messages"]
        meta = ft.get("metadata", {})
        assistant_turns = [m["content"] for m in messages if m.get("role") == "assistant"]
        if not all(isinstance(c, str) for c in assistant_turns):
            raise TypeError(f"Non-string assistant message in {row['trajectory_id']}")

        t_turns = len(assistant_turns)
        crit_step = int(row["critical_failure_step"])
        num_steps = int(row["num_steps"])

        if num_steps == len(messages):
            num_steps_eq_msg_len += 1
        if meta.get("steps") == t_turns:
            meta_steps_eq_t += 1
        if meta.get("environment") == row["task_type"]:
            meta_env_eq_task_type += 1
        if bool(meta.get("won", False)):
            won_true_count += 1
        if crit_step < 1 or crit_step > t_turns:
            out_of_range_rows.append(
                {
                    "trajectory_id": str(row["trajectory_id"]),
                    "split": str(row["split"]),
                    "task_type": str(row["task_type"]),
                    "critical_failure_step": crit_step,
                    "assistant_turns_T": t_turns,
                    "num_steps": num_steps,
                    "metadata_steps": meta.get("steps"),
                }
            )

        rows.append(
            {
                "trajectory_id": str(row["trajectory_id"]),
                "split": str(row["split"]),
                "env": str(row["task_type"]),
                "llm_model": str(row["llm_model"]),
                "critical_failure_step": crit_step,
                "T": t_turns,
                "num_steps": num_steps,
                "assistant_turns": assistant_turns,
            }
        )

    parsed_df = pd.DataFrame(rows)
    env_counts = {e: int((parsed_df["env"] == e).sum()) for e in ENVS}
    if env_counts != {"alfworld": 100, "webshop": 50, "gaia": 50}:
        raise ValueError(f"Unexpected environment counts: {env_counts}")

    audit = {
        "repo_id": REPO_ID,
        "split_counts": split_counts,
        "split_env_counts": split_env_counts,
        "total_rows": n_raw_rows,
        "unique_trajectory_ids": n_unique_ids,
        "duplicate_ids_dropped": n_raw_rows - n_unique_ids,
        "env_counts": env_counts,
        "num_steps_equals_message_count_rows": num_steps_eq_msg_len,
        "metadata_steps_equals_T_rows": meta_steps_eq_t,
        "metadata_env_equals_task_type_rows": meta_env_eq_task_type,
        "won_true_rows": won_true_count,
        "critical_failure_step_min": int(parsed_df["critical_failure_step"].min()),
        "critical_failure_step_max": int(parsed_df["critical_failure_step"].max()),
        "assistant_turns_min": int(parsed_df["T"].min()),
        "assistant_turns_max": int(parsed_df["T"].max()),
        "out_of_range_rows": out_of_range_rows,
    }
    return parsed_df, audit


def predict_position_step(q: float, t_turns: np.ndarray) -> np.ndarray:
    """Predict 1-based step 1 + round(q * (T - 1)) for an array of turn counts T."""
    return np.array([1 + round(q * (int(t) - 1)) for t in t_turns], dtype=int)


def fit_best_q(
    t_turns: np.ndarray,
    y_true: np.ndarray,
    envs: np.ndarray | None = None,
    objective: str = "overall",
) -> tuple[float, float, list[float]]:
    """Choose q in {0.00, 0.01, ..., 1.00} maximizing exact-step accuracy on training data."""
    q_grid = [round(i * 0.01, 2) for i in range(101)]
    scores: list[float] = []
    for q in q_grid:
        preds = predict_position_step(q, t_turns)
        if objective == "overall":
            sc = float(np.mean(preds == y_true))
        elif objective == "macro_env":
            assert envs is not None
            sc = float(np.mean([np.mean(preds[envs == e] == y_true[envs == e]) for e in ENVS]))
        else:
            raise ValueError(f"Unknown objective: {objective}")
        scores.append(sc)

    best_score = max(scores)
    tied_qs = [q for q, sc in zip(q_grid, scores) if abs(sc - best_score) <= 1e-12]
    return tied_qs[0], best_score, tied_qs


def run_oof_position_prior(
    df: pd.DataFrame,
    splitter: Any,
    groups: pd.Series | None = None,
    objective: str = "overall",
    per_env: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Fit and score the relative-position prior out of fold."""
    t_all = df["T"].to_numpy()
    y_all = df["critical_failure_step"].to_numpy()
    env_all = df["env"].to_numpy()
    preds = np.zeros(len(df), dtype=int)
    fold_details: list[dict[str, Any]] = []

    split_iter = (
        splitter.split(df, df["env"], groups) if groups is not None else splitter.split(df, df["env"])
    )
    for fold_idx, (tr_idx, te_idx) in enumerate(split_iter):
        if per_env:
            chosen_q: dict[str, float] = {}
            for e in ENVS:
                tr_mask = env_all[tr_idx] == e
                te_mask = env_all[te_idx] == e
                q_e, _, _ = fit_best_q(t_all[tr_idx][tr_mask], y_all[tr_idx][tr_mask], objective="overall")
                chosen_q[e] = q_e
                preds[te_idx[te_mask]] = predict_position_step(q_e, t_all[te_idx][te_mask])
            fold_details.append(
                {
                    "fold": fold_idx,
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(te_idx)),
                    "chosen_q_by_env": chosen_q,
                }
            )
        else:
            best_q, best_train_acc, tied_qs = fit_best_q(
                t_all[tr_idx], y_all[tr_idx], envs=env_all[tr_idx], objective=objective
            )
            preds[te_idx] = predict_position_step(best_q, t_all[te_idx])
            fold_details.append(
                {
                    "fold": fold_idx,
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(te_idx)),
                    "chosen_q": best_q,
                    "train_accuracy": round(best_train_acc * 100.0, 4),
                    "tied_qs": tied_qs,
                }
            )
    return preds, fold_details


def predict_r2a_first_turn(assistant_turns: list[str]) -> tuple[int, bool]:
    """Return 1-based index of first assistant turn matching R2a union, else T."""
    t_turns = len(assistant_turns)
    for step_idx, content in enumerate(assistant_turns, start=1):
        if R2A_UNION_REGEX.search(content):
            return step_idx, True
    return t_turns, False


def score_predictions(df: pd.DataFrame, preds: np.ndarray) -> dict[str, Any]:
    """Compute per-environment exact-step accuracy, equal average, and overall accuracy."""
    y_true = df["critical_failure_step"].to_numpy()
    envs = df["env"].to_numpy()
    per_env: dict[str, dict[str, Any]] = {}
    for e in ENVS:
        mask = envs == e
        n_total = int(mask.sum())
        n_correct = int((preds[mask] == y_true[mask]).sum())
        acc_pct = 100.0 * n_correct / n_total
        per_env[e] = {
            "correct": n_correct,
            "total": n_total,
            "accuracy_pct": round(acc_pct, 2),
        }

    eq_avg = float(np.mean([per_env[e]["accuracy_pct"] for e in ENVS]))
    overall_correct = int((preds == y_true).sum())
    overall_total = int(len(y_true))
    return {
        "per_env": per_env,
        "equal_avg_pct": round(eq_avg, 2),
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "overall_pct": round(100.0 * overall_correct / overall_total, 2),
    }


def main() -> None:
    out_dir = Path(os.environ.get("CATCHBENCH_PUBLISHED_OUT", Path(__file__).resolve().parent / "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    df, audit = load_agenterrorbench()

    # 1. Relative-position prior (primary: StratifiedGroupKFold grouped by trajectory_id,
    #    stratified by env, overall exact-step accuracy on each training fold).
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    preds_prior, prior_folds = run_oof_position_prior(
        df, sgkf, groups=df["trajectory_id"], objective="overall", per_env=False
    )
    res_prior = score_predictions(df, preds_prior)
    res_prior["folds"] = prior_folds

    # 2. Last step T
    preds_last = df["T"].to_numpy()
    res_last = score_predictions(df, preds_last)

    # 3. First assistant turn matching R2a union, else T
    r2a_pairs = [predict_r2a_first_turn(turns) for turns in df["assistant_turns"]]
    preds_r2a = np.array([p[0] for p in r2a_pairs], dtype=int)
    r2a_matched_flags = np.array([p[1] for p in r2a_pairs], dtype=bool)
    res_r2a = score_predictions(df, preds_r2a)
    res_r2a["matched_trajectory_count"] = int(r2a_matched_flags.sum())
    res_r2a["fallback_to_T_count"] = int((~r2a_matched_flags).sum())

    # Sensitivity checks for the relative-position prior
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    preds_prior_skf, folds_skf = run_oof_position_prior(df, skf, groups=None, objective="overall")
    preds_prior_macro, folds_macro = run_oof_position_prior(
        df, sgkf, groups=df["trajectory_id"], objective="macro_env"
    )
    preds_prior_per_env, folds_per_env = run_oof_position_prior(
        df, sgkf, groups=df["trajectory_id"], objective="overall", per_env=True
    )

    # Build comparison table beside published Table 1 rows
    table_rows = [
        {
            "method": "AgentDebug (published Table 1)",
            "source": "published",
            "alfworld_pct": PUBLISHED_TABLE1["AgentDebug"]["alfworld"],
            "webshop_pct": PUBLISHED_TABLE1["AgentDebug"]["webshop"],
            "gaia_pct": PUBLISHED_TABLE1["AgentDebug"]["gaia"],
            "equal_avg_pct": PUBLISHED_TABLE1["AgentDebug"]["equal_avg"],
            "overall_pct": None,
        },
        {
            "method": "Direct Prompting (published Table 1)",
            "source": "published",
            "alfworld_pct": PUBLISHED_TABLE1["Direct Prompting"]["alfworld"],
            "webshop_pct": PUBLISHED_TABLE1["Direct Prompting"]["webshop"],
            "gaia_pct": PUBLISHED_TABLE1["Direct Prompting"]["gaia"],
            "equal_avg_pct": PUBLISHED_TABLE1["Direct Prompting"]["equal_avg"],
            "overall_pct": None,
        },
        {
            "method": "Binary Search (published Table 1)",
            "source": "published",
            "alfworld_pct": PUBLISHED_TABLE1["Binary Search"]["alfworld"],
            "webshop_pct": PUBLISHED_TABLE1["Binary Search"]["webshop"],
            "gaia_pct": PUBLISHED_TABLE1["Binary Search"]["gaia"],
            "equal_avg_pct": PUBLISHED_TABLE1["Binary Search"]["equal_avg"],
            "overall_pct": None,
        },
        {
            "method": "Brute Force (published Table 1)",
            "source": "published",
            "alfworld_pct": PUBLISHED_TABLE1["Brute Force"]["alfworld"],
            "webshop_pct": PUBLISHED_TABLE1["Brute Force"]["webshop"],
            "gaia_pct": PUBLISHED_TABLE1["Brute Force"]["gaia"],
            "equal_avg_pct": PUBLISHED_TABLE1["Brute Force"]["equal_avg"],
            "overall_pct": None,
        },
        {
            "method": "Relative-position prior (5-fold OOF)",
            "source": "trivial_reader",
            "alfworld_pct": res_prior["per_env"]["alfworld"]["accuracy_pct"],
            "webshop_pct": res_prior["per_env"]["webshop"]["accuracy_pct"],
            "gaia_pct": res_prior["per_env"]["gaia"]["accuracy_pct"],
            "equal_avg_pct": res_prior["equal_avg_pct"],
            "overall_pct": res_prior["overall_pct"],
        },
        {
            "method": "Last step T",
            "source": "trivial_reader",
            "alfworld_pct": res_last["per_env"]["alfworld"]["accuracy_pct"],
            "webshop_pct": res_last["per_env"]["webshop"]["accuracy_pct"],
            "gaia_pct": res_last["per_env"]["gaia"]["accuracy_pct"],
            "equal_avg_pct": res_last["equal_avg_pct"],
            "overall_pct": res_last["overall_pct"],
        },
        {
            "method": "First R2a match else T",
            "source": "trivial_reader",
            "alfworld_pct": res_r2a["per_env"]["alfworld"]["accuracy_pct"],
            "webshop_pct": res_r2a["per_env"]["webshop"]["accuracy_pct"],
            "gaia_pct": res_r2a["per_env"]["gaia"]["accuracy_pct"],
            "equal_avg_pct": res_r2a["equal_avg_pct"],
            "overall_pct": res_r2a["overall_pct"],
        },
    ]

    results = {
        "dataset_audit": audit,
        "protocol": {
            "step_index": "1-based assistant turn index (1..T)",
            "folds": f"StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True, random_state={SEED}) stratified by task_type, grouped by trajectory_id",
            "r2a_regex": R2A_UNION_REGEX.pattern,
            "r2a_flags": "IGNORECASE",
        },
        "published_table1": PUBLISHED_TABLE1,
        "readers": {
            "relative_position_prior": res_prior,
            "last_step_T": res_last,
            "r2a_first_match_else_T": res_r2a,
        },
        "sensitivity": {
            "relative_position_prior_stratified_kfold": {
                **score_predictions(df, preds_prior_skf),
                "folds": folds_skf,
            },
            "relative_position_prior_macro_env_objective": {
                **score_predictions(df, preds_prior_macro),
                "folds": folds_macro,
            },
            "relative_position_prior_per_env_q": {
                **score_predictions(df, preds_prior_per_env),
                "folds": folds_per_env,
            },
        },
        "comparison_table": table_rows,
    }

    json_path = out_dir / "aeb_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = out_dir / "aeb_table.csv"
    fieldnames = [
        "method",
        "source",
        "alfworld_pct",
        "webshop_pct",
        "gaia_pct",
        "equal_avg_pct",
        "overall_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    print("=== AgentErrorBench Dataset Audit ===")
    print(f"Splits: {audit['split_counts']} -> total {audit['total_rows']}, unique trajectory_id: {audit['unique_trajectory_ids']}")
    print(f"Environments: {audit['env_counts']}")
    print(f"num_steps == len(messages): {audit['num_steps_equals_message_count_rows']}/{audit['total_rows']}")
    print(f"metadata.steps == T (assistant turns): {audit['metadata_steps_equals_T_rows']}/{audit['total_rows']}")
    print(f"Out-of-range critical_failure_step > T: {audit['out_of_range_rows']}")
    print()
    print("=== Exact-Step Accuracy (%) Comparison ===")
    header = f"{'Method':<38} {'ALFWorld':>9} {'WebShop':>9} {'GAIA':>9} {'Eq.Avg':>9} {'Overall':>9}"
    print(header)
    print("-" * len(header))
    for r in table_rows:
        ov = f"{r['overall_pct']:.2f}" if r["overall_pct"] is not None else "   --"
        print(
            f"{r['method']:<38} {r['alfworld_pct']:>8.2f}% {r['webshop_pct']:>8.2f}% "
            f"{r['gaia_pct']:>8.2f}% {r['equal_avg_pct']:>8.2f}% {ov:>9}"
        )


if __name__ == "__main__":
    main()
