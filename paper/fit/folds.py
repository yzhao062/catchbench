"""The readers' outer and inner folds (``paper/data/folds.json``), read the way ``cbi.folds`` reads them.

Outer, seed 20261128: SWE-Gym five folds stratified by class, by run; tau-bench five folds grouped by (domain,
task_id) and stratified by domain. Inner folds sit inside each outer training partition with the same grouping. The
file stores run keys and each board's digest, and ``Folds`` refuses a board with a different digest. ``_deal`` is the
stratified round-robin dealer the R5 pools use for their own inner folds.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .boards import Board

FOLDS_PATH = Path(__file__).resolve().parents[1] / "data" / "folds.json"


def derived_seed(seed: int, corpus: str, outer_fold: int) -> int:
    digest = hashlib.sha256(f"{seed}|{corpus}|inner|outer-fold-{outer_fold}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _deal(units: list[str], strata: dict[str, str], n_folds: int, seed: int) -> dict[str, int]:
    """Assign each unit (a group key) to a fold, stratified by ``strata[unit]``."""
    rng = np.random.default_rng(seed)
    cursor = 0
    out: dict[str, int] = {}
    for stratum in sorted(set(strata[u] for u in units)):
        members = sorted(u for u in units if strata[u] == stratum)
        order = rng.permutation(len(members))
        for pos, j in enumerate(order):
            out[members[j]] = (cursor + pos) % n_folds
        cursor = (cursor + len(members)) % n_folds
    return out


def _by_group(board: Board, ids: np.ndarray) -> dict[str, int]:
    out: dict[str, int] = {}
    for r, f in zip(board.runs, ids):
        if out.setdefault(r.group_str, int(f)) != int(f):
            raise ValueError(f"group {r.group_str} spans two folds")
    return out


class Folds:
    """Read-only view of ``folds.json`` aligned to a board by run key."""

    def __init__(self, data: dict):
        self.data = data
        self.seed = data["seed"]
        self.n_folds = data["n_folds"]

    def _corpus(self, board: Board) -> dict:
        spec = self.data["corpora"][board.corpus]
        if spec["board_digest"] != board.digest():
            raise ValueError(f"{board.corpus}: board differs from the one the folds were made for "
                             f"({board.digest()[:12]} != {spec['board_digest'][:12]})")
        return spec

    def outer_ids(self, board: Board) -> np.ndarray:
        """Outer fold id per board run, in board order."""
        outer = self._corpus(board)["outer"]
        return np.array([outer[r.key_str] for r in board.runs], dtype=np.int64)

    def inner_ids(self, board: Board, outer_fold: int) -> np.ndarray:
        """Inner fold id per board run for outer fold ``outer_fold``; -1 for the held-out runs."""
        assign = self._corpus(board)["inner"][str(outer_fold)]["assign"]
        return np.array([assign.get(r.key_str, -1) for r in board.runs], dtype=np.int64)

    def outer_by_group(self, board: Board) -> dict[str, int]:
        """Outer fold of each group: ``domain|task_id`` on tau-bench, the run key on SWE-Gym."""
        return _by_group(board, self.outer_ids(board))

    def inner_by_group(self, board: Board, outer_fold: int) -> dict[str, int]:
        """Inner fold of each training group for ``outer_fold``; the held-out groups are absent."""
        ids = self.inner_ids(board, outer_fold)
        return {g: f for g, f in _by_group(board, ids).items() if f >= 0}

    def inner_seed(self, board: Board, outer_fold: int) -> int:
        return self._corpus(board)["inner"][str(outer_fold)]["seed"]

    def train_test(self, board: Board, outer_fold: int):
        """(train indices, test indices) into the board for one outer fold."""
        ids = self.outer_ids(board)
        return np.flatnonzero(ids != outer_fold), np.flatnonzero(ids == outer_fold)


def load_folds(path: Path | str | None = None, swegym_version: str | None = None) -> Folds:
    return Folds(json.loads(Path(path or FOLDS_PATH).read_text(encoding="utf-8")))
