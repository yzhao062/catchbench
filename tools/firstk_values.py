"""Recompute every first-k value of the SWE-Gym and tau-bench boards and write the values record.

The first-k protocol scores every detection and early-warning reader on one fixed assignment of five
folds (``data/firstk/folds.json``) with the within-fold AUC, and takes every interval from 10,000 paired
cluster-bootstrap draws (``catchbench.firstk``). This script fits the supervised entrants with the
classes of this package and reads the saved score vectors of the label-free entrants from
``data/firstk/scores/`` (``tools/firstk_scores.py`` writes them). It calls no model and uses no network.

Run from the repository root; GRADE's experiment modules come from ``GRADE_DIR``::

    HF_HUB_OFFLINE=1 GRADE_DIR=/path/to/grade python tools/firstk_values.py

The default output is ``data/firstk/firstk_values.json``; ``--out`` writes elsewhere (``--check`` compares
a fresh computation with the committed record instead of writing, and exits 1 on a difference above
``--tolerance``; exit 3 when GRADE or the cached corpora are absent). About a minute after the corpora are
cached.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the first-k records never touch the Hub
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread: the values record must not depend on the core count
sys.dont_write_bytecode = True

import torch  # noqa: E402,F401  (macOS OpenMP: import torch before numpy and scikit-learn)

import argparse  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # spurious macOS BLAS matmul flags

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catchbench import firstk  # noqa: E402

SPLINE_TOLERANCE = 2e-3  # the largest numpy-release movement of a spline cell or interval end seen: 0.001


def _leaves(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{prefix}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, f"{prefix}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield prefix, float(o)


def compare(new: dict, old: dict, tolerance: float) -> list[str]:
    """The numeric leaves of the two records that differ by more than ``tolerance`` (run times excluded)."""
    skip = ("/meta/seconds", "/meta/numpy")
    a = {k: v for k, v in _leaves(new) if not k.startswith(skip)}
    b = {k: v for k, v in _leaves(old) if not k.startswith(skip)}
    out = [f"only in the fresh record: {k}" for k in sorted(set(a) - set(b))]
    out += [f"only in the committed record: {k}" for k in sorted(set(b) - set(a))]
    out += [f"{k}: fresh {a[k]:.9f}, committed {b[k]:.9f}" for k in sorted(set(a) & set(b))
            if abs(a[k] - b[k]) > tolerance]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="output file (default: data/firstk/firstk_values.json)")
    parser.add_argument("--scores", type=Path, default=None,
                        help="directory of the label-free score vectors (default: data/firstk/scores)")
    parser.add_argument("--check", action="store_true",
                        help="recompute and compare with the committed record instead of writing")
    parser.add_argument("--tolerance", type=float, default=5e-7,
                        help="largest accepted difference of a numeric leaf with --check")
    args = parser.parse_args()
    import catchbench

    print(f"catchbench from {Path(catchbench.__file__).resolve()}", flush=True)
    try:
        values = firstk.compute_values(args.scores)
    except (ImportError, OSError, RuntimeError) as error:
        if args.check:  # GRADE, the cached corpora, or the graph stack is absent: say so, and do not call it a mismatch
            print(f"cannot recompute offline: {type(error).__name__}: {str(error)[:200]}")
            return 3
        raise
    if args.check:
        committed = firstk.load_values()
        tolerance = args.tolerance
        if values["meta"]["numpy"] != committed["meta"]["numpy"]:
            # The two spline arms (size curve, size curve + dependencies) move with the numpy release: under
            # numpy 2.5.4 against the recorded 2.2.6 their cells moved by up to 0.001 and nothing else moved.
            tolerance = max(tolerance, SPLINE_TOLERANCE)
            print(f"numpy {values['meta']['numpy']} against the recorded {committed['meta']['numpy']}: "
                  f"tolerance {tolerance:g}")
        delta = compare(values, committed, tolerance)
        for line in delta[:40]:
            print("DIFFERS", line)
        print(f"{len(delta)} difference(s) above {tolerance:g}" if delta else "the committed record is current")
        return 1 if delta else 0
    path = firstk.write_values(values, args.out)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
