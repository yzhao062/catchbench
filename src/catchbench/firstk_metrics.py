"""Within-fold AUC and the paired cluster bootstrap that the first-k protocol reports.

The first-k protocol (``catchbench.firstk``) scores every SWE-Gym and tau-bench detection and
early-warning reader on ONE fixed assignment of five folds. This module holds the two statistics it
reads, so that a reader of the code can check them without the experiments that first wrote them.

Within-fold AUC. A pair is one failed run and one resolved run that share a fold. The score is the
sum of credits over those pairs (1 for a concordant pair, 0.5 for a tie) divided by the number of
pairs, not a mean of per-fold AUCs. Every entrant of a board is scored on the same pairs, including
the entrants that never see a label.

Paired cluster bootstrap. One matrix of multiplicity weights is drawn once per corpus (10,000 draws,
seed 20261128). SWE-Gym resamples runs within class. tau-bench resamples (domain, task) clusters
within domain, so the four attempts at a drawn task travel together. The same draws are applied to
every entrant and every prefix, so a difference between two entrants is a paired difference, draw by
draw. The weighted AUC of a draw equals the AUC of the resampled data set, because each resampled
copy keeps the fold of its run. A draw with no pair gives NaN and is counted.

The numbers this module returns equal those of ``cbi.metrics`` in the catchbench-impact experiments
(the values record ``data/firstk/firstk_values.json`` was written by this code and compared with the
earlier one), and ``tests/test_firstk_metrics.py`` checks the weighted AUC against explicit
resampling.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SEED = 20261128
N_BOOT = 10_000


@dataclass(frozen=True)
class Pairs:
    """The failed-successful pairs that count: ``mask[a, b] = 1`` when failed ``pos[a]`` and
    successful ``neg[b]`` share a fold."""
    pos: np.ndarray
    neg: np.ndarray
    mask: np.ndarray

    @property
    def n_pairs(self) -> int:
        return int(self.mask.sum())


def _codes(values) -> np.ndarray:
    return np.unique(np.asarray(values), return_inverse=True)[1].reshape(-1)


def make_pairs(y, fold) -> Pairs:
    y = np.asarray(y)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1 (1 = failed)")
    f = _codes(fold)
    if len(f) != len(y):
        raise ValueError("y and fold differ in length")
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    mask = f[pos][:, None] == f[neg][None, :]
    return Pairs(pos=pos, neg=neg, mask=mask.astype(np.float64))


def concordance(score, pairs: Pairs) -> np.ndarray:
    """Credit matrix: 1 where the failed run scores higher, 0.5 on ties, 0 otherwise, times the mask."""
    s = np.asarray(score, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    sp = s[pairs.pos][:, None]
    sn = s[pairs.neg][None, :]
    return ((sp > sn) + 0.5 * (sp == sn)) * pairs.mask


def within_fold_auc(y, score, fold) -> float:
    pairs = make_pairs(y, fold)
    n = pairs.n_pairs
    if n == 0:
        return float("nan")
    return float(concordance(score, pairs).sum() / n)


class BootDraws:
    """Multiplicity weights ``W[b, cluster]`` for ``n_boot`` draws over a fixed board.

    ``cluster`` and ``stratum`` are per-run strings in board order. Clusters are resampled with
    replacement within their stratum, the number drawn equal to the stratum's cluster count.
    Clusters and strata are sorted by name before drawing, so the draw depends on the seed and the
    keys, not on the order the runs were loaded in.
    """

    def __init__(self, cluster, stratum, n_boot: int = N_BOOT, seed: int = SEED):
        cluster = np.asarray([str(c) for c in cluster], dtype=object)
        stratum = np.asarray([str(s) for s in stratum], dtype=object)
        names = sorted(set(cluster))
        pos = {c: i for i, c in enumerate(names)}
        self.run_cluster = np.array([pos[c] for c in cluster], dtype=np.int64)
        stratum_of: dict = {}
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
        """Weights of the given runs for the given draws: shape (draws, len(run_idx))."""
        return self.W[rows][:, self.run_cluster[np.asarray(run_idx)]]


def board_draws(spec: dict, corpus: str, n_boot: int = N_BOOT, seed: int = SEED) -> BootDraws:
    """The draws of one corpus of a fold file: SWE-Gym runs within class, tau-bench tasks within domain."""
    entry = spec["corpora"][corpus]
    if corpus == "tau":
        return BootDraws(entry["group"], entry["domain"], n_boot, seed)
    return BootDraws(entry["keys"], [str(v) for v in entry["labels"]], n_boot, seed)


def percentile_interval(draws, level: float = 0.95) -> tuple[float, float]:
    d = np.asarray(draws, dtype=np.float64)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return float("nan"), float("nan")
    a = (1.0 - level) / 2.0
    return float(np.quantile(d, a)), float(np.quantile(d, 1.0 - a))


@dataclass
class PointBoot:
    """One reader: the point estimate and its bootstrap distribution."""
    point: float
    draws: np.ndarray
    n_pairs: int

    @property
    def n_undefined(self) -> int:
        return int(np.isnan(self.draws).sum())

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        return percentile_interval(self.draws, level)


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


def difference_of_differences(a: Difference, b: Difference) -> Difference:
    return Difference(point=a.point - b.point, draws=a.draws - b.draws)


@dataclass
class Point:
    """Rows scored at one point (one prefix, or the whole trace) for a set of readers."""
    y: np.ndarray
    fold: np.ndarray
    scores: dict
    pairs: Pairs = field(init=False)

    def __post_init__(self):
        self.y = np.asarray(self.y)
        self.pairs = make_pairs(self.y, self.fold)


def bootstrap_point(draws: BootDraws, point: Point, chunk: int = 2000) -> dict[str, PointBoot]:
    """Bootstrap AUC of every reader of ``point`` under the shared draws."""
    pairs = point.pairs
    conc = {name: concordance(s, pairs) for name, s in point.scores.items()}
    out = {name: np.empty(draws.n_boot) for name in conc}
    run_idx = np.arange(len(point.y))
    for start in range(0, draws.n_boot, chunk):
        rows = slice(start, min(start + chunk, draws.n_boot))
        w = draws.run_weights(run_idx, rows).astype(np.float64)
        wp, wn = w[:, pairs.pos], w[:, pairs.neg]
        # errstate: macOS Accelerate BLAS can raise spurious divide, overflow, and invalid flags from
        # matmul on finite input. The finiteness checks below replace those warnings.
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
    return {name: PointBoot(point=float(c.sum() / n) if n else float("nan"), draws=out[name], n_pairs=n)
            for name, c in conc.items()}


def expand_draw(draws: BootDraws, b: int, n_runs: int) -> np.ndarray:
    """Positions of the resampled rows of draw ``b``: a run appears as many times as its cluster was
    drawn. Used by the tests as an independent check."""
    w = draws.run_weights(np.arange(n_runs), slice(b, b + 1))[0]
    return np.repeat(np.arange(n_runs), w)
