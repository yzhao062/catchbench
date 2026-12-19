"""AUC code shared by every reader (plan section 3, Metrics M1, and Folds and intervals).

Within-fold AUC (M1), as the plan states it:

    Every E1 AUC compares only failed and successful runs scored by the same outer fit:
    within-fold concordant pairs, ties at half credit, divided by the number of within-fold
    failed-successful pairs, with the same pairs for every reader, fixed judges included. Pooling
    scores across folds would let a reader that ranks nothing inside any fold move away from 0.5
    through the folds' different survivor class rates. The within-agent-model AUC on tau-bench
    uses only the pairs whose two runs also share an agent model, pooled over folds and models.

``within_fold_auc(y, score, fold, group=None)``: label 1 = failed; a pair is (failed i, successful
j) with ``fold[i] == fold[j]`` and, when ``group`` is given, ``group[i] == group[j]`` (the
within-agent-model AUC passes the agent model). The value is the sum of credits over all such
pairs divided by their count (not a mean of per-fold AUCs). It is NaN when no pair exists.

``pooled_auc`` is sklearn's ``roc_auc_score`` and is meant for G0 (the published pooled cells)
only.

Paired cluster bootstrap. ``BootDraws`` fixes ONE set of multiplicity weights over the whole
board: SWE-Gym resamples runs within class, tau-bench resamples (domain, task_id) tasks within
domain, so every surviving attempt of a drawn task is carried with it. The same draw is applied at
every k and at POST, to every reader, so readers, points, and prefix-to-POST changes are paired
draw by draw. Fold ids stay fixed. The weighted AUC of a draw is
``sum w_i w_j credit_ij / sum w_i w_j`` over the same within-fold pairs, which equals the AUC of
the resampled data set (each resampled copy keeps the fold of its run). A draw with no pair gives
NaN and is counted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# cbi.SEED (the fixed seed of every fold and bootstrap draw), inlined so this package imports nothing else.
SEED = 20261128

N_BOOT = 10_000


# --------------------------------------------------------------------------------------------
# Point estimates
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Pairs:
    """The failed-successful pairs that count: ``mask[a, b] = 1`` when failed ``pos[a]`` and
    successful ``neg[b]`` share a fold (and a group)."""
    pos: np.ndarray
    neg: np.ndarray
    mask: np.ndarray

    @property
    def n_pairs(self) -> int:
        return int(self.mask.sum())


def _codes(values) -> np.ndarray:
    arr = np.asarray(values)
    return np.unique(arr, return_inverse=True)[1].reshape(-1)


def make_pairs(y, fold, group=None) -> Pairs:
    y = np.asarray(y)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1 (1 = failed)")
    f = _codes(fold)
    if len(f) != len(y):
        raise ValueError("y and fold differ in length")
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    mask = f[pos][:, None] == f[neg][None, :]
    if group is not None:
        g = _codes(group)
        if len(g) != len(y):
            raise ValueError("y and group differ in length")
        mask &= g[pos][:, None] == g[neg][None, :]
    return Pairs(pos=pos, neg=neg, mask=mask.astype(np.float64))


def concordance(score, pairs: Pairs) -> np.ndarray:
    """Credit matrix: 1 where the failed run scores higher, 0.5 on ties, 0 otherwise, times mask."""
    s = np.asarray(score, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    sp = s[pairs.pos][:, None]
    sn = s[pairs.neg][None, :]
    return ((sp > sn) + 0.5 * (sp == sn)) * pairs.mask


def within_fold_auc(y, score, fold, group=None) -> float:
    pairs = make_pairs(y, fold, group)
    n = pairs.n_pairs
    if n == 0:
        return float("nan")
    return float(concordance(score, pairs).sum() / n)


def n_within_fold_pairs(y, fold, group=None) -> int:
    return make_pairs(y, fold, group).n_pairs


def pooled_auc(y, score) -> float:
    """sklearn ROC-AUC over all rows at once (G0 reproduction of the published cells only)."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


# --------------------------------------------------------------------------------------------
# Paired cluster bootstrap
# --------------------------------------------------------------------------------------------

class BootDraws:
    """Multiplicity weights ``W[b, cluster]`` for ``n_boot`` draws over a fixed board.

    ``cluster`` and ``stratum`` are per-run string arrays in board order. Clusters are resampled
    with replacement within their stratum, the number drawn equal to the stratum's cluster count.
    Clusters and strata are sorted by name before drawing, so the draw depends on the seed and
    the keys, not on the order the board was loaded in.
    """

    def __init__(self, cluster, stratum, n_boot: int = N_BOOT, seed: int = SEED):
        cluster = np.asarray([str(c) for c in cluster], dtype=object)
        stratum = np.asarray([str(s) for s in stratum], dtype=object)
        names = sorted(set(cluster))
        self.cluster_names = names
        pos = {c: i for i, c in enumerate(names)}
        self.run_cluster = np.array([pos[c] for c in cluster], dtype=np.int64)
        stratum_of = {}
        for c, s in zip(cluster, stratum):
            if stratum_of.setdefault(c, s) != s:
                raise ValueError(f"cluster {c} spans two strata")
        self.n_boot = n_boot
        self.seed = seed
        rng = np.random.default_rng(seed)
        weights = np.zeros((n_boot, len(names)), dtype=np.int32)
        for s in sorted(set(stratum_of.values())):
            cols = [pos[c] for c in names if stratum_of[c] == s]
            n = len(cols)
            weights[:, cols] = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)
        self.W = weights

    def run_weights(self, run_idx, rows=slice(None)) -> np.ndarray:
        """Weights of the given board runs for the given draws: shape (draws, len(run_idx))."""
        return self.W[rows][:, self.run_cluster[np.asarray(run_idx)]]


def board_draws(board, n_boot: int = N_BOOT, seed: int = SEED) -> BootDraws:
    """SWE-Gym: runs within class. tau-bench: tasks within domain."""
    if board.corpus == "taubench":
        return BootDraws(board.group_strs(), [r.domain for r in board.runs], n_boot, seed)
    return BootDraws(board.key_strs(), [str(r.label) for r in board.runs], n_boot, seed)


@dataclass
class PointBoot:
    """One reader at one point: the point estimate and its bootstrap distribution."""
    point: float
    draws: np.ndarray
    n_pairs: int

    @property
    def n_undefined(self) -> int:
        return int(np.isnan(self.draws).sum())

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        return percentile_interval(self.draws, level)


def percentile_interval(draws, level: float = 0.95) -> tuple[float, float]:
    d = np.asarray(draws, dtype=np.float64)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return float("nan"), float("nan")
    a = (1.0 - level) / 2.0
    return float(np.quantile(d, a)), float(np.quantile(d, 1.0 - a))


@dataclass
class Difference:
    point: float
    draws: np.ndarray

    @property
    def n_undefined(self) -> int:
        return int(np.isnan(self.draws).sum())

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        return percentile_interval(self.draws, level)


def difference(a: PointBoot, b: PointBoot) -> Difference:
    """a minus b, draw by draw (both must come from the same ``BootDraws``)."""
    if a.draws.shape != b.draws.shape:
        raise ValueError("draw counts differ")
    return Difference(point=a.point - b.point, draws=a.draws - b.draws)


@dataclass
class Point:
    """Rows scored at one point (one k, or POST) for a set of readers.

    ``run_idx`` are board indices of the rows (survivors), ``y`` their labels, ``fold`` their
    outer fold ids, ``scores`` maps reader name to a score array aligned with ``run_idx``, and
    ``group`` (optional) further restricts pairs, for example to the same agent model.
    """
    run_idx: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    scores: dict
    group: np.ndarray | None = None
    pairs: Pairs = field(init=False)

    def __post_init__(self):
        self.run_idx = np.asarray(self.run_idx)
        self.y = np.asarray(self.y)
        self.pairs = make_pairs(self.y, self.fold, self.group)


def bootstrap_point(draws: BootDraws, point: Point, chunk: int = 2000) -> dict[str, PointBoot]:
    """Bootstrap AUC of every reader of ``point`` under the shared draws."""
    pairs = point.pairs
    conc = {name: concordance(s, pairs) for name, s in point.scores.items()}
    results = {}
    out = {name: np.empty(draws.n_boot) for name in conc}
    for start in range(0, draws.n_boot, chunk):
        rows = slice(start, min(start + chunk, draws.n_boot))
        w = draws.run_weights(point.run_idx, rows).astype(np.float64)
        wp, wn = w[:, pairs.pos], w[:, pairs.neg]
        # errstate: macOS Accelerate BLAS can raise spurious divide, overflow, and invalid flags
        # from matmul on finite input. The finiteness checks below replace those warnings.
        with np.errstate(all="ignore"):
            den = ((wp @ pairs.mask) * wn).sum(axis=1)
            if not np.isfinite(den).all():
                raise FloatingPointError("non-finite pair weights in the bootstrap")
            for name, c in conc.items():
                num = ((wp @ c) * wn).sum(axis=1)
                if not np.isfinite(num).all():
                    raise FloatingPointError(f"non-finite concordance sum for reader {name}")
                out[name][rows] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    n = pairs.n_pairs
    for name, c in conc.items():
        est = float(c.sum() / n) if n else float("nan")
        results[name] = PointBoot(point=est, draws=out[name], n_pairs=n)
    return results


def expand_draw(draws: BootDraws, b: int, run_idx) -> np.ndarray:
    """Positions (into ``run_idx``) of the resampled rows of draw ``b``: a run appears as many
    times as its cluster was drawn. Used by the tests as an independent check."""
    w = draws.run_weights(run_idx, slice(b, b + 1))[0]
    return np.repeat(np.arange(len(w)), w)
