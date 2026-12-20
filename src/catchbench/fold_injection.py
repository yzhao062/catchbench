"""Injectable outer-fold assignment for the supervised detection readers and the AUC of every reader.

By default a supervised reader of the POST detection board and of the LIVE prefix scan is scored on five
seeds of row-level ``StratifiedKFold`` folds, and an unsupervised detector (one that never sees a label)
is scored by one ROC-AUC over all of its runs. This module lets a caller replace both rules with ONE fixed
assignment of runs to folds, for example the first-k assignment of the CatchBench impact experiments
(``experiments/catchbench-impact/cbi/folds.py``, exported by ``g0/firstk/export_folds.py``):

- a supervised reader fits on the four folds it is not scored on and predicts the fifth, once per fixed
  fold; the seed loop of the code that calls it is kept, so a seed-dependent estimator keeps its own seeds
  and a deterministic one repeats the same fit;
- the AUC is the within-fold AUC: the sum of credits (1 concordant, 0.5 tied) over the failed-successful
  pairs that share a fold, divided by the number of such pairs (not a mean of per-fold AUCs). A reader
  that never sees a label is scored on the same pairs, so every entrant of a board is scored alike.

The assignment is read from a JSON file written by the exporter: per corpus, the run labels in board order
and one fold id per run. The corpus of a call is identified by the label vector (length and content), and a
vector that matches no corpus raises, so a population that differs from the exported one cannot be scored
by accident. Nothing here is active until ``install(path)`` is called or the environment variable
``CATCHBENCH_FOLDS`` names the file; with neither, every function falls back to the earlier behaviour.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from catchbench.swegym_board import check_board_identity

ENV = "CATCHBENCH_FOLDS"

_ACTIVE: "FoldAssignment | None" = None
_ENV_CHECKED = False


class FoldAssignment:
    """A run-to-fold mapping per corpus, matched to a call by its label vector."""

    def __init__(
        self,
        data: dict,
        path: str | None = None,
        *,
        swegym_board: str | None = None,
    ) -> None:
        self.path = path
        self.n_folds = int(data["n_folds"])
        self.corpora = {}
        self.board_identities: dict[str, str | None] = {}
        for name, spec in data["corpora"].items():
            labels = np.asarray(spec["labels"], dtype=np.int64)
            fold = np.asarray(spec["fold"], dtype=np.int64)
            if len(labels) != len(fold):
                raise ValueError(f"{name}: labels and folds differ in length")
            if set(np.unique(fold).tolist()) != set(range(self.n_folds)):
                raise ValueError(f"{name}: folds {sorted(set(fold.tolist()))} are not 0..{self.n_folds - 1}")
            self.corpora[name] = (labels, fold)
            self.board_identities[name] = spec.get("board_identity")
        if "swegym" in self.corpora:
            check_board_identity(
                self.board_identities["swegym"],
                board=swegym_board,
                source=path or "fold assignment",
            )

    def match(self, y: Sequence[int]) -> tuple[str, np.ndarray]:
        """The corpus whose label vector equals ``y`` and its fold ids; raises if none does."""
        y = np.asarray(y, dtype=np.int64)
        for name, (labels, fold) in self.corpora.items():
            if len(labels) == len(y) and np.array_equal(labels, y):
                if name == "swegym":
                    check_board_identity(
                        self.board_identities.get(name),
                        source=self.path or "fold assignment",
                    )
                return name, fold
        sizes = {name: len(lab) for name, (lab, _) in self.corpora.items()}
        raise ValueError(f"fold injection: a label vector of length {len(y)} matches no exported "
                         f"corpus (sizes {sizes}, or the labels differ in content or order)")

    def fold_ids(self, y: Sequence[int]) -> np.ndarray:
        return self.match(y)[1].copy()

    def splits(self, y: Sequence[int]) -> list[tuple[np.ndarray, np.ndarray]]:
        """(train, test) index arrays, one per fold, in fold order."""
        fold = self.fold_ids(y)
        return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(self.n_folds)]


def load(path: str | os.PathLike, *, swegym_board: str | None = None) -> FoldAssignment:
    return FoldAssignment(
        json.loads(Path(path).read_text(encoding="utf-8")),
        str(path),
        swegym_board=swegym_board,
    )


def install(
    path: str | os.PathLike | FoldAssignment | None,
    *,
    swegym_board: str | None = None,
) -> FoldAssignment | None:
    """Activate an assignment (a path or a loaded ``FoldAssignment``); ``None`` deactivates."""
    global _ACTIVE, _ENV_CHECKED
    _ENV_CHECKED = True
    if path is None:
        _ACTIVE = None
    elif isinstance(path, FoldAssignment):
        if "swegym" in path.corpora:
            check_board_identity(
                path.board_identities.get("swegym"),
                board=swegym_board,
                source=path.path or "fold assignment",
            )
        _ACTIVE = path
    else:
        _ACTIVE = load(path, swegym_board=swegym_board)
    return _ACTIVE


def active() -> FoldAssignment | None:
    """The installed assignment, or the one ``CATCHBENCH_FOLDS`` names, or ``None``."""
    global _ACTIVE, _ENV_CHECKED
    if _ACTIVE is None and not _ENV_CHECKED:
        _ENV_CHECKED = True
        path = os.environ.get(ENV)
        if path:
            _ACTIVE = load(path)
    return _ACTIVE


def split_pairs(X, y, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The five (train, test) pairs for ``seed``: the injected assignment when one is active (the seed is
    then irrelevant to the partition), else ``StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)``."""
    inj = active()
    if inj is not None:
        return inj.splits(y)
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in skf.split(X, y)]


def within_fold_auc(y: Sequence[int], score: Sequence[float], fold: Sequence[int]) -> float:
    """Sum of credits over the failed-successful pairs that share a fold, divided by the pair count."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    fold = np.asarray(fold)
    num = 0.0
    den = 0
    for f in np.unique(fold):
        m = fold == f
        pos = score[m & (y == 1)]
        neg = score[m & (y == 0)]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        num += float((diff > 0).sum() + 0.5 * (diff == 0).sum())
        den += len(pos) * len(neg)
    return float(num / den) if den else float("nan")


def run_auc(y: Sequence[int], score: Sequence[float]) -> float:
    """ROC-AUC of a score vector over runs: the within-fold AUC when an assignment is active, else the
    pooled ROC-AUC (the earlier rule for a reader that never sees a label)."""
    inj = active()
    if inj is None:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y, score))
    return within_fold_auc(y, score, inj.fold_ids(y))
