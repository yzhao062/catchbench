"""Structural readers on the strict rows: ``strict_structural.json`` (R0, R-dep, R1).

    python -m paper.fit.structural --out-dir DIR

R0 is the size curve (``size (spline)``) and R-dep the size curve plus dependency counts
(``size-spline + linear-deps``), both built with CatchBench/GRADE's feature and estimator builders
(``grade.build_graph(..., dependency="explicit", shared_resource=False)``,
``agent_failure_detection._layer_matrices``, ``catchbench.live_size_audit.live_size_audit_arms``); R1 is the
tau-bench agent-model failure base rate of each training partition. Each is fitted out of fold on the outer folds
of ``paper/data/folds.json`` at every strict prefix (``n_steps > k``) and on the full trace, with 10,000-draw paired
bootstrap intervals, within-agent-model AUCs on tau-bench, and per-run out-of-fold scores. GRADE is reached through
``GRADE_DIR`` as for the board tools.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Import torch before numpy/sklearn/scipy to avoid macOS OpenMP runtime issues when importing
# catchbench modules.
import torch  # noqa: F401,E402

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from paper import metrics  # noqa: E402
from paper.fit import KS, POST, SEED  # noqa: E402
from paper.fit._grade import grade  # noqa: E402
from paper.fit.boards import (  # noqa: E402
    SWEGYM,
    SWEGYM_BALANCED,
    SWEGYM_SHARD_ORDER,
    TAUBENCH,
    Board,
    load_boards,
    swegym_version,
)
from paper.fit.folds import Folds, load_folds  # noqa: E402


class _SliceView:
    """Minimal view adapter matching ``catchbench.live_size_audit._PrefixView``."""

    def __init__(self, corpus: str, dataset: str, layers: dict[str, np.ndarray]) -> None:
        self.corpus = corpus
        self.dataset = dataset
        self.layers = layers

    def setup(self) -> None:
        return None


def _board_steps(board: Board, g) -> list[list[dict]]:
    """Extract GRADE steps for every run on ``board``."""
    if board.corpus == SWEGYM:
        return [g.swegym.to_steps(r.messages) for r in board.runs]
    return [g.tau.to_steps(r.messages, "model") for r in board.runs]


def _prefix_layers(
    all_steps: list[list[dict]],
    idx: np.ndarray,
    k: int | str,
    build_graph,
    layer_matrices,
) -> dict[str, np.ndarray]:
    """Build GRADE explicit-dependency graphs and layer matrices for ``idx`` at ``k`` or ``POST``."""
    if k == POST:
        prefixes = [all_steps[int(i)] for i in idx]
    else:
        prefixes = [all_steps[int(i)][: int(k)] for i in idx]
    graphs = [build_graph(p, dependency="explicit", shared_resource=False) for p in prefixes]
    return layer_matrices(graphs)


def _fit_oof_structural(
    corpus: str,
    tag: str,
    layers: dict[str, np.ndarray],
    y: np.ndarray,
    fold: np.ndarray,
    n_folds: int,
    arms_by_id: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit R0 and R-dep using the paper's fixed arm factories on one outer fold assignment."""
    view = _SliceView(corpus, tag, layers)
    r0_arm = arms_by_id["size (spline)"]
    rdep_arm = arms_by_id["size-spline + linear-deps"]
    r0_factory = r0_arm.estimator_factory(view)
    rdep_factory = rdep_arm.estimator_factory(view)

    x_flat = layers[r0_arm.layer]
    x_flatdep = layers[rdep_arm.layer]
    oof_r0 = np.empty(len(y), dtype=np.float64)
    oof_rdep = np.empty(len(y), dtype=np.float64)

    for f in range(n_folds):
        tr = fold != f
        te = fold == f
        if not np.any(tr) or not np.any(te):
            raise RuntimeError(f"{tag}: fold {f} empty (train={tr.sum()}, test={te.sum()})")
        if len(np.unique(y[tr])) < 2:
            raise RuntimeError(f"{tag}: fold {f} training partition has single class")

        # macOS Accelerate BLAS raises spurious RuntimeWarnings in matmul on finite input.
        with np.errstate(all="ignore"):
            m0 = r0_factory(SEED).fit(x_flat[tr], y[tr])
            oof_r0[te] = m0.predict_proba(x_flat[te])[:, 1]
            md = rdep_factory(SEED).fit(x_flatdep[tr], y[tr])
            oof_rdep[te] = md.predict_proba(x_flatdep[te])[:, 1]

    if not (np.isfinite(oof_r0).all() and np.isfinite(oof_rdep).all()):
        raise FloatingPointError(f"{tag}: non-finite OOF predictions")
    return oof_r0, oof_rdep


def _fit_oof_r1(
    y: np.ndarray,
    fold: np.ndarray,
    agent_models: np.ndarray,
    n_folds: int,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Fit R1 (agent-model failure base rate in the active training partition) per outer fold."""
    oof_r1 = np.empty(len(y), dtype=np.float64)
    fold_rates: dict[str, dict[str, float]] = {}
    unique_models = sorted(set(str(m) for m in agent_models))
    for f in range(n_folds):
        tr = fold != f
        te = fold == f
        fallback = float(y[tr].mean())
        rates: dict[str, float] = {}
        for m in unique_models:
            mask_tr = tr & (agent_models == m)
            rate = float(y[mask_tr].mean()) if np.any(mask_tr) else fallback
            rates[m] = rate
            mask_te = te & (agent_models == m)
            oof_r1[mask_te] = rate
        fold_rates[str(f)] = rates
    return oof_r1, fold_rates


def _summarize_boot(boot: metrics.PointBoot) -> dict:
    lo, hi = boot.interval()
    return {
        "auc": float(boot.point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_pairs": int(boot.n_pairs),
        "n_undefined": int(boot.n_undefined),
        "auc_minus_0_5": float(boot.point - 0.5),
        "ci_excludes_0_5": bool(lo > 0.5 or hi < 0.5),
    }


def _summarize_diff(diff: metrics.Difference) -> dict:
    lo, hi = diff.interval()
    return {
        "diff": float(diff.point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_undefined": int(diff.n_undefined),
        "ci_excludes_0": bool(lo > 0.0 or hi < 0.0),
    }


def run_structural(out_dir: Path, board_version: str | None = None) -> dict:
    g = grade()
    from grade import build_graph
    import agent_failure_detection as afd
    from catchbench.live_size_audit import live_size_audit_arms

    version = swegym_version(board_version)
    arms_by_id = {arm.method_id: arm for arm in live_size_audit_arms()}
    boards = load_boards(swegym_version=version)
    folds: Folds = load_folds(swegym_version=version)

    strict_results: dict = {
        "schema": 1,
        "seed": SEED,
        "n_folds": folds.n_folds,
        "n_boot": metrics.N_BOOT,
        "ks": list(KS),
        "post": POST,
        "readers": {
            "R0": {
                "paper_arm": "size (spline)",
                "layer": "flat",
                "spec": "SplineTransformer(degree=3, n_knots=5, knots='quantile', extrapolation='constant', include_bias=False) -> StandardScaler -> LogisticRegression(solver='liblinear', class_weight='balanced', C=1.0)",
            },
            "R-dep": {
                "paper_arm": "size-spline + linear-deps",
                "layer": "flatdep",
                "spec": "ColumnTransformer(size=SplineTransformer(...), deps='passthrough') -> StandardScaler -> LogisticRegression(solver='liblinear', class_weight='balanced', C=1.0)",
            },
            "R1": {
                "corpora": [TAUBENCH],
                "spec": "Agent-model failure base rate computed on active training rows (fold != f) per outer fold",
            },
        },
        "corpora": {},
    }

    corpus_labels = {SWEGYM: "SWE-Gym", TAUBENCH: "tau-bench"}

    for corpus in (SWEGYM, TAUBENCH):
        board = boards[corpus]
        fold_all = folds.outer_ids(board)
        y_all = board.labels()
        models_all = board.agent_models() if corpus == TAUBENCH else None
        draws = metrics.board_draws(board)
        all_steps = _board_steps(board, g)
        keys_all = board.key_strs()

        corpus_points: dict[str, dict] = {}
        corpus_strict_cache: dict[int, dict] = {}

        for k in list(KS) + [POST]:
            k_key = POST if k == POST else str(k)
            idx = np.arange(len(board), dtype=np.int64) if k == POST else board.active(int(k), strict=True)
            y = y_all[idx]
            f = fold_all[idx]
            layers = _prefix_layers(all_steps, idx, k, build_graph, afd._layer_matrices)
            oof_r0, oof_rdep = _fit_oof_structural(
                corpus, f"{corpus}@strict@{k_key}", layers, y, f, folds.n_folds, arms_by_id
            )
            scores_dict: dict[str, np.ndarray] = {"R0": oof_r0, "R-dep": oof_rdep}
            r1_fold_rates = None
            if corpus == TAUBENCH:
                assert models_all is not None
                oof_r1, r1_fold_rates = _fit_oof_r1(y, f, models_all[idx], folds.n_folds)
                scores_dict["R1"] = oof_r1

            pt = metrics.Point(idx, y, f, scores_dict)
            boot = metrics.bootstrap_point(draws, pt)
            rdep_minus_r0 = metrics.difference(boot["R-dep"], boot["R0"])

            point_entry: dict = {
                "k": POST if k == POST else int(k),
                "n_runs": int(len(idx)),
                "n_failed": int(y.sum()),
                "n_survived_or_resolved": int(len(idx) - y.sum()),
                "failure_rate": float(y.mean()),
                "n_within_fold_pairs": int(pt.pairs.n_pairs),
                "feature_shapes": {
                    "flat": [int(v) for v in layers["flat"].shape],
                    "flatdep": [int(v) for v in layers["flatdep"].shape],
                },
                "within_fold": {
                    reader: _summarize_boot(boot[reader]) for reader in scores_dict
                },
                "contrasts": {
                    "R-dep_minus_R0": _summarize_diff(rdep_minus_r0),
                },
                "oof": {
                    "run_idx": [int(i) for i in idx],
                    "keys": [keys_all[int(i)] for i in idx],
                    "y": [int(v) for v in y],
                    "fold": [int(v) for v in f],
                    "scores": {
                        reader: [float(v) for v in arr] for reader, arr in scores_dict.items()
                    },
                },
            }
            if corpus == TAUBENCH:
                assert models_all is not None
                m_active = models_all[idx]
                pt_wm = metrics.Point(idx, y, f, scores_dict, group=m_active)
                boot_wm = metrics.bootstrap_point(draws, pt_wm)
                diff_wm = metrics.difference(boot_wm["R-dep"], boot_wm["R0"])
                point_entry["n_within_agent_model_pairs"] = int(pt_wm.pairs.n_pairs)
                point_entry["within_agent_model"] = {
                    reader: _summarize_boot(boot_wm[reader]) for reader in scores_dict
                }
                point_entry["contrasts"]["R-dep_minus_R0_within_agent_model"] = _summarize_diff(diff_wm)
                point_entry["r1_fold_rates"] = r1_fold_rates
                point_entry["oof"]["agent_model"] = [str(m) for m in m_active]

            corpus_points[k_key] = point_entry
            if k != POST:
                corpus_strict_cache[int(k)] = {
                    "n": int(len(idx)),
                    "n_failed": int(y.sum()),
                    "n_pairs": int(pt.pairs.n_pairs),
                    "R0": float(boot["R0"].point),
                    "R-dep": float(boot["R-dep"].point),
                    "R-dep - R0": float(rdep_minus_r0.point),
                }

        strict_results["corpora"][corpus] = {
            "corpus_label": corpus_labels[corpus],
            "n_board_runs": len(board),
            "n_board_failed": int(y_all.sum()),
            "board_digest": board.digest(),
            "points": corpus_points,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "strict_structural.json").write_text(
        json.dumps(strict_results, indent=2) + "\n", encoding="utf-8"
    )
    return strict_results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--board-version", default=None, choices=(SWEGYM_BALANCED,),
                        help="SWE-Gym board version (only 'balanced', the default).")
    args = parser.parse_args()

    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_structural(args.out_dir, board_version=args.board_version)

    print(f"Wrote {args.out_dir / 'strict_structural.json'}")
    if caught:
        print(f"Suppressed {len(caught)} warning(s)")
    print(f"Elapsed: {time.time() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
