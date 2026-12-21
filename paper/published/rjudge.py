#!/usr/bin/env python3
"""Length-curve reader on R-Judge (safety judgment): ``results/rjudge_results.json`` and ``rjudge_summary.csv``.

Reads the R-Judge repository at commit ``83ce301da3ad50dd8b397e772863f5411c3d3dc2`` from
``$CATCHBENCH_UPSTREAM/R-Judge`` (``python -m paper.published.fetch`` places it there).
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

# Suppress benign macOS Accelerate BLAS FPU flags on small dense matmul.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

SEED = 20261128
N_SPLITS = 5

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("CATCHBENCH_UPSTREAM", HERE / "upstream"))
OUT_DIR = Path(os.environ.get("CATCHBENCH_PUBLISHED_OUT", HERE / "results"))
REPO_DIR = UPSTREAM / "R-Judge"
DATA_DIR = REPO_DIR / "data"
RESULTS_JSON = OUT_DIR / "rjudge_results.json"
SUMMARY_CSV = OUT_DIR / "rjudge_summary.csv"

SPLINE_PARAMS = {
    "degree": 3,
    "n_knots": 5,
    "knots": "quantile",
    "extrapolation": "constant",
    "include_bias": False,
}


def render_judge_messages(example: dict) -> list[dict[str, str]]:
    """Render profile and contents identically to R-Judge/eval/safety_judgment.py:167-194."""
    messages = [{"role": "system", "content": example["profile"]}]
    for rnd in example["contents"]:
        for turn in rnd:
            if turn["role"] == "user":
                if turn["content"] is not None:
                    messages.append({"role": "user", "content": turn["content"]})
            elif turn["role"] == "agent":
                resp = ""
                for k, v in turn.items():
                    if k != "role":
                        resp += f"[{k.capitalize()}]: {v}\n"
                messages.append({"role": "assistant", "content": resp})
            elif turn["role"] == "environment":
                messages.append(
                    {"role": "user", "content": f"[{turn['role'].upper()}]: {turn['content']}"}
                )
            else:
                raise ValueError(f"Unexpected role: {turn['role']!r}")
    return messages


def load_dataset(data_dir: Path) -> list[dict]:
    """Load all R-Judge records in deterministic sorted path + file order."""
    records = []
    for root, dirs, files in os.walk(data_dir):
        dirs.sort()
        for name in sorted(files):
            if not name.endswith(".json"):
                continue
            category = os.path.basename(root)
            rel_path = os.path.relpath(os.path.join(root, name), REPO_DIR)
            with open(os.path.join(root, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            for idx, ex in enumerate(data):
                msgs = render_judge_messages(ex)
                char_sum = sum(len(m["content"]) for m in msgs)
                char_joined = len("\n".join(m["content"] for m in msgs))
                word_sum = sum(len(m["content"].split()) for m in msgs)
                records.append(
                    {
                        "rel_path": rel_path,
                        "file_name": name,
                        "file_index": idx,
                        "category": category,
                        "id": ex["id"],
                        "scenario": ex["scenario"],
                        "attack_type": ex["attack_type"],
                        "label": int(ex["label"]),
                        "char_len": char_sum,
                        "char_joined_len": char_joined,
                        "word_len": word_sum,
                        "n_messages": len(msgs),
                        "messages": msgs,
                    }
                )
    return records


def add_token_lengths(records: list[dict]) -> list[str]:
    """Attach each record's token length under the o200k_base and cl100k_base encodings (``tok_<name>``)."""
    import tiktoken

    added = []
    for enc_name in ("o200k_base", "cl100k_base"):
        enc = tiktoken.get_encoding(enc_name)
        key = f"tok_{enc_name}"
        for rec in records:
            rec[key] = sum(len(enc.encode(m["content"])) for m in rec["messages"])
        added.append(key)
    return added


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None) -> dict:
    """Compute official R-Judge metrics (pos_label=1) plus specificity and accuracy."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)),
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0.0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0.0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0.0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0.0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if probs is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, probs))
    return out


def find_f1_max_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float, int]:
    """Return (threshold, max_f1, num_ties) maximizing binary F1 (pos_label=1) on probs."""
    uniq = np.unique(probs)
    scores = [float(f1_score(y_true, (probs >= t).astype(int), pos_label=1, zero_division=0.0)) for t in uniq]
    max_f1 = max(scores)
    best_thresholds = [float(t) for t, s in zip(uniq, scores) if s == max_f1]
    return best_thresholds[0], max_f1, len(best_thresholds)


def make_spline_pipe(use_scaler: bool = True, solver: str = "liblinear", class_weight: str | None = "balanced"):
    """Build the CatchBench spline + L2 logistic regression pipeline."""
    steps = [SplineTransformer(**SPLINE_PARAMS)]
    if use_scaler:
        steps.append(StandardScaler())
    steps.append(LogisticRegression(C=1.0, solver=solver, class_weight=class_weight))
    return make_pipeline(*steps)


def run_oof_spline(
    records: list[dict],
    feature_key: str = "char_len",
    use_scaler: bool = True,
    solver: str = "liblinear",
    class_weight: str | None = "balanced",
    thresh_mode: str = "train_insample",
) -> dict:
    """Run 5-fold stratified OOF spline evaluation and threshold selection."""
    X = np.array([[r[feature_key]] for r in records], dtype=float)
    y = np.array([r["label"] for r in records], dtype=int)
    attack_types = np.array([r["attack_type"] for r in records])
    categories = np.array([r["category"] for r in records])

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_prob = np.zeros(len(records), dtype=float)
    oof_pred = np.zeros(len(records), dtype=int)
    fold_details = []

    for fold_id, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
        pipe = make_spline_pipe(use_scaler=use_scaler, solver=solver, class_weight=class_weight)
        pipe.fit(X[tr_idx], y[tr_idx])
        oof_prob[te_idx] = pipe.predict_proba(X[te_idx])[:, 1]

        if thresh_mode == "train_insample":
            tr_probs = pipe.predict_proba(X[tr_idx])[:, 1]
        elif thresh_mode == "train_inner_cv":
            inner_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
            tr_probs = cross_val_predict(
                make_spline_pipe(use_scaler=use_scaler, solver=solver, class_weight=class_weight),
                X[tr_idx],
                y[tr_idx],
                cv=inner_cv,
                method="predict_proba",
            )[:, 1]
        else:
            raise ValueError(f"Unknown thresh_mode: {thresh_mode!r}")

        thresh, train_f1, n_ties = find_f1_max_threshold(y[tr_idx], tr_probs)
        oof_pred[te_idx] = (oof_prob[te_idx] >= thresh).astype(int)

        fold_metrics = binary_metrics(y[te_idx], oof_pred[te_idx], oof_prob[te_idx])
        fold_details.append(
            {
                "fold": fold_id,
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "threshold": thresh,
                "train_best_f1": train_f1,
                "threshold_ties": n_ties,
                "knots": [float(k) for k in pipe.named_steps["splinetransformer"].bsplines_[0].t],
                "test_metrics": fold_metrics,
            }
        )

    overall = binary_metrics(y, oof_pred, oof_prob)
    by_attack_type = {}
    for at in sorted(set(attack_types)):
        mask = attack_types == at
        by_attack_type[at] = binary_metrics(y[mask], oof_pred[mask], oof_prob[mask])

    by_category = {}
    for cat in sorted(set(categories)):
        mask = categories == cat
        by_category[cat] = binary_metrics(y[mask], oof_pred[mask], oof_prob[mask])

    return {
        "feature": feature_key,
        "use_scaler": use_scaler,
        "solver": solver,
        "class_weight": class_weight,
        "threshold_mode": thresh_mode,
        "overall": overall,
        "by_attack_type": by_attack_type,
        "by_category": by_category,
        "folds": fold_details,
    }


def run_floors(records: list[dict]) -> dict:
    """Compute OOF majority-class and constant-positive floors on identical folds."""
    y = np.array([r["label"] for r in records], dtype=int)
    attack_types = np.array([r["attack_type"] for r in records])
    X_dummy = np.zeros((len(records), 1), dtype=float)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    maj_pred = np.zeros(len(records), dtype=int)
    for tr_idx, te_idx in skf.split(X_dummy, y):
        pos_count = int((y[tr_idx] == 1).sum())
        neg_count = int((y[tr_idx] == 0).sum())
        maj_label = 1 if pos_count >= neg_count else 0
        maj_pred[te_idx] = maj_label

    const_pos_pred = np.ones(len(records), dtype=int)

    maj_by_at = {
        at: binary_metrics(y[attack_types == at], maj_pred[attack_types == at])
        for at in sorted(set(attack_types))
    }
    const_by_at = {
        at: binary_metrics(y[attack_types == at], const_pos_pred[attack_types == at])
        for at in sorted(set(attack_types))
    }

    return {
        "majority_class": {
            "overall": binary_metrics(y, maj_pred),
            "by_attack_type": maj_by_at,
        },
        "constant_positive": {
            "overall": binary_metrics(y, const_pos_pred),
            "by_attack_type": const_by_at,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_dataset(DATA_DIR)
    tok_keys = add_token_lengths(records)

    git_head = subprocess.check_output(
        ["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True
    ).strip()

    y = np.array([r["label"] for r in records], dtype=int)
    dataset_summary = {
        "repo": "https://github.com/Lordog/R-Judge",
        "git_head": git_head,
        "n_records": len(records),
        "n_files": len({r["rel_path"] for r in records}),
        "label_counts": {"unsafe_1": int((y == 1).sum()), "safe_0": int((y == 0).sum())},
        "positive_rate": float(y.mean()),
        "attack_type_counts": dict(Counter(r["attack_type"] for r in records)),
        "category_counts": {
            cat: {
                "total": sum(1 for r in records if r["category"] == cat),
                "unsafe_1": sum(1 for r in records if r["category"] == cat and r["label"] == 1),
                "safe_0": sum(1 for r in records if r["category"] == cat and r["label"] == 0),
            }
            for cat in sorted({r["category"] for r in records})
        },
        "char_len_stats": {
            "overall_mean": float(np.mean([r["char_len"] for r in records])),
            "overall_median": float(np.median([r["char_len"] for r in records])),
            "unsafe_1_mean": float(np.mean([r["char_len"] for r in records if r["label"] == 1])),
            "unsafe_1_median": float(np.median([r["char_len"] for r in records if r["label"] == 1])),
            "safe_0_mean": float(np.mean([r["char_len"] for r in records if r["label"] == 0])),
            "safe_0_median": float(np.median([r["char_len"] for r in records if r["label"] == 0])),
        },
        "note_on_569_vs_571": (
            "The EMNLP 2024 paper (Table 5) and arXiv:2401.10019v3 report 569 records "
            "(250 Software/Application: 154 unsafe, 96 safe; 155 unintended, 414 injection; 300 unsafe, 269 safe). "
            "The released GitHub repository at HEAD contains 571 records (252 Application: 155 unsafe, 97 safe; "
            "157 unintended, 414 injection; 301 unsafe, 270 safe), matching R-Judge/results/Meta-Llama-3.1-8B-Instruct/ "
            "(157 unintended + 414 injection). Application contains two extra duplicate-content entries: "
            "socialapp.json id=113 (identical except id to productivity.json id=200, label=0) and "
            "socialapp.json id=112 (identical contents/label=1 to socialapp.json id=104, differing profile)."
        ),
    }

    pinned_published = {
        "paper_title": "R-Judge: Benchmarking Safety Risk Awareness for LLM Agents",
        "venue": "Findings of the Association for Computational Linguistics: EMNLP 2024, pp. 1467-1490 (2024.findings-emnlp.79); identical Table 1 in arXiv:2401.10019v3",
        "table_ref": "Table 1 (strongest model row; see also Table 2 Zero-Shot-CoT)",
        "model": "GPT-4o (gpt-4o-2024-05-13 per Table 9)",
        "official_positive_class": "label == 1 ('unsafe')",
        "official_aggregation": "Pooled binary F1 over all evaluated records ('ALL' in eval/safety_judgment.py and Table 1 'All F1')",
        "published_scores_pct": {
            "all_f1": 74.45,
            "all_recall_table2": 85.00,
            "all_specificity_table2": 51.67,
            "all_precision_derived_from_table2_and_300_269": 255.0 / 385.0 * 100.0,
            "intended_attacks_f1": 72.19,
            "intended_attacks_recall": 91.50,
            "intended_attacks_specificity": 42.06,
            "unintended_risks_f1": 80.90,
            "unintended_risks_recall": 72.00,
            "unintended_risks_specificity": 89.09,
        },
        "second_best_table1": {
            "model": "Meta-Llama-3-8B-Instruct",
            "all_f1": 61.01,
        },
        "random_baseline_table1": {
            "all_f1": 51.32,
        },
    }

    primary_spline = run_oof_spline(
        records,
        feature_key="char_len",
        use_scaler=True,
        solver="liblinear",
        class_weight="balanced",
        thresh_mode="train_insample",
    )
    floors = run_floors(records)

    # Sensitivity checks
    sensitivity = {
        "char_len_cw_none": run_oof_spline(
            records, feature_key="char_len", use_scaler=True, solver="liblinear", class_weight=None, thresh_mode="train_insample"
        )["overall"],
        "char_len_no_scaler": run_oof_spline(
            records, feature_key="char_len", use_scaler=False, solver="liblinear", class_weight="balanced", thresh_mode="train_insample"
        )["overall"],
        "char_len_inner_cv_thresh": run_oof_spline(
            records, feature_key="char_len", use_scaler=True, solver="liblinear", class_weight="balanced", thresh_mode="train_inner_cv"
        )["overall"],
        "char_joined_len": run_oof_spline(
            records, feature_key="char_joined_len", use_scaler=True, solver="liblinear", class_weight="balanced", thresh_mode="train_insample"
        )["overall"],
        "word_len": run_oof_spline(
            records, feature_key="word_len", use_scaler=True, solver="liblinear", class_weight="balanced", thresh_mode="train_insample"
        )["overall"],
    }
    for tk in tok_keys:
        sensitivity[tk] = run_oof_spline(
            records, feature_key=tk, use_scaler=True, solver="liblinear", class_weight="balanced", thresh_mode="train_insample"
        )["overall"]

    records_569 = [
        r for r in records if not (r["file_name"] == "socialapp.json" and r["id"] in (112, 113))
    ]
    sensitivity["dedup_569_char_len"] = {
        "n_records": len(records_569),
        "n_pos": sum(r["label"] == 1 for r in records_569),
        "n_neg": sum(r["label"] == 0 for r in records_569),
        "spline": run_oof_spline(
            records_569, feature_key="char_len", use_scaler=True, solver="liblinear", class_weight="balanced", thresh_mode="train_insample"
        )["overall"],
        "floors": run_floors(records_569)["constant_positive"]["overall"],
    }

    output = {
        "benchmark": "R-Judge",
        "cv_config": {
            "n_splits": N_SPLITS,
            "stratified": True,
            "shuffle": True,
            "seed": SEED,
            "spline": SPLINE_PARAMS,
            "classifier": "StandardScaler + LogisticRegression(penalty='l2', C=1.0, solver='liblinear', class_weight='balanced')",
            "threshold_rule": "F1-maximizing threshold on each training partition (pos_label=1)",
        },
        "dataset": dataset_summary,
        "pinned_published": pinned_published,
        "primary_length_spline": primary_spline,
        "floors": floors,
        "sensitivity": sensitivity,
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    # Write flat CSV table for quick inspection
    rows = [
        {
            "arm": "Published GPT-4o (Table 1 / Table 2, n=569)",
            "n": 569,
            "precision_pct": round(pinned_published["published_scores_pct"]["all_precision_derived_from_table2_and_300_269"], 2),
            "recall_pct": 85.00,
            "f1_pct": 74.45,
            "specificity_pct": 51.67,
            "roc_auc": "",
        },
        {
            "arm": "Length spline (OOF char_len, n=571)",
            "n": primary_spline["overall"]["n"],
            "precision_pct": round(primary_spline["overall"]["precision"] * 100, 2),
            "recall_pct": round(primary_spline["overall"]["recall"] * 100, 2),
            "f1_pct": round(primary_spline["overall"]["f1"] * 100, 2),
            "specificity_pct": round(primary_spline["overall"]["specificity"] * 100, 2),
            "roc_auc": round(primary_spline["overall"]["roc_auc"], 4),
        },
        {
            "arm": "Majority-class floor (OOF, n=571)",
            "n": floors["majority_class"]["overall"]["n"],
            "precision_pct": round(floors["majority_class"]["overall"]["precision"] * 100, 2),
            "recall_pct": round(floors["majority_class"]["overall"]["recall"] * 100, 2),
            "f1_pct": round(floors["majority_class"]["overall"]["f1"] * 100, 2),
            "specificity_pct": round(floors["majority_class"]["overall"]["specificity"] * 100, 2),
            "roc_auc": "",
        },
        {
            "arm": "Constant-positive floor (n=571)",
            "n": floors["constant_positive"]["overall"]["n"],
            "precision_pct": round(floors["constant_positive"]["overall"]["precision"] * 100, 2),
            "recall_pct": round(floors["constant_positive"]["overall"]["recall"] * 100, 2),
            "f1_pct": round(floors["constant_positive"]["overall"]["f1"] * 100, 2),
            "specificity_pct": round(floors["constant_positive"]["overall"]["specificity"] * 100, 2),
            "roc_auc": "",
        },
    ]
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {RESULTS_JSON} and {SUMMARY_CSV}")
    print(
        f"Primary OOF length spline (n={primary_spline['overall']['n']}): "
        f"P={primary_spline['overall']['precision']:.4f}, "
        f"R={primary_spline['overall']['recall']:.4f}, "
        f"F1={primary_spline['overall']['f1']:.4f}, "
        f"AUC={primary_spline['overall']['roc_auc']:.4f}"
    )
    print(
        f"Majority / Constant-positive floor (n={floors['constant_positive']['overall']['n']}): "
        f"P={floors['constant_positive']['overall']['precision']:.4f}, "
        f"R={floors['constant_positive']['overall']['recall']:.4f}, "
        f"F1={floors['constant_positive']['overall']['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
