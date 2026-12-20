"""Score the entrants that never see a label, and the PyGOD initialization-seed sweep, for the first-k record.

A label-free entrant (random, ECOD, the PyOD extras, DOMINANT, GUARDIAN, CONAD, AnomalyDAE, GAAN, and the
LIVE prefix scans of ECOD and the dependency span) fits once on all runs, so its score vector does not
depend on any fold. The board read one pooled ROC-AUC from that vector. The first-k protocol reads the
within-fold AUC of the SAME vector (``catchbench.firstk``), so the vectors are saved once, here.

Three modes, all offline and with no model call::

    python tools/firstk_scores.py unsup swegym            # every label-free vector of one corpus
    python tools/firstk_scores.py unsup tau --no-pygod    # skip the four PyGOD entrants (default environment)
    python tools/firstk_scores.py seed tau pygod-anomalydae 3   # one detector, one corpus, one seed
    python tools/firstk_scores.py sweep --jobs 6          # the 160-task, twenty-seed PyGOD sweep, then pack

The PyGOD entrants need ``pygod``. The default environment does not carry it, so run those modes with an
environment that does (pygod 1.1.0, torch 2.12.1, pyod 3.6.7 produced the committed vectors). The
unsupervised mode takes about eight minutes per corpus, nearly all of it GAAN. A seed task takes 14 s
(DOMINANT) to 210 s (GAAN on tau-bench) on one thread. ``--out`` redirects the files (default
``data/firstk/scores``); ``seed`` and ``sweep`` write ``pygod_seed/<corpus>__<detector>__<seed>.npy`` (SWE-Gym
vectors under ``pygod_seed/<board identity>/``) and a file that exists is skipped, so the sweep can be restarted. ``pack`` (run at the end of ``sweep``) writes
``pygod_seed_<corpus>.npz``, the form ``catchbench.firstk`` and ``tools/pygod_seed_stability.py --firstk`` read.
``--corpora`` restricts ``sweep`` and ``pack`` to one corpus, so a SWE-Gym rebuild leaves ``pygod_seed_tau.npz``
untouched (its PyGOD scores move between machines).
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
sys.dont_write_bytecode = True

import torch  # noqa: E402,F401

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # macOS BLAS flags spurious matmul warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catchbench import firstk  # noqa: E402

DETECTORS = firstk.PYGOD_DETECTORS
SEEDS = tuple(range(20))


def seed_name(corpus: str, detector: str, seed: int) -> str:
    return f"{corpus}__{detector.replace(' ', '_').replace('(', '').replace(')', '')}__{seed}"


def unsup(corpus: str, out: Path, no_pygod: bool) -> None:
    from sklearn.metrics import roc_auc_score

    from catchbench import fold_injection as fi
    from catchbench.detection import GuardianDetection, PostDetection, PyGODDetection, PyODFlatten, RandomDetection  # noqa: F401
    from catchbench.live import _OnlineScore, _PrefixECOD, _mean_span
    from catchbench.pygod_extra import AnomalyDAEDetection, CONADDetection, GAANDetection
    from catchbench.pyod_extra import COPODDetection, HBOSDetection, IForestDetection, KNNDetection, LOFDetection
    from catchbench.swegym_board import swegym_board_identity, swegym_board_version

    board = swegym_board_version() if corpus == "swegym" else None
    assert fi.active() is None, "score the label-free vectors with no fold injection"
    out.mkdir(parents=True, exist_ok=True)
    task, live = firstk.tasks(corpus, board=board)
    y = np.asarray(task.y)
    arms = [RandomDetection(), PyODFlatten(), PyGODDetection(), GuardianDetection(), IForestDetection(),
            KNNDetection(), LOFDetection(), COPODDetection(), HBOSDetection(), CONADDetection(),
            AnomalyDAEDetection(), GAANDetection()]
    if no_pygod:
        arms = [a for a in arms if not a.method_id.startswith("pygod")]
    suffix = "_nopygod" if no_pygod else ""
    arrays, meta = {}, {"corpus": corpus, "n": int(len(y)), "n_failed": int(y.sum()), "entrants": {}, "live": {}}
    if corpus == "swegym":
        identity = swegym_board_identity(board)
        arrays["board_identity"] = np.asarray(identity, dtype="U64")
        meta["board"] = board
        meta["board_identity"] = identity
    for arm in arms:
        t = time.time()
        sm = np.atleast_2d(arm.score_matrix(task))
        pooled = float(np.mean([roc_auc_score(y, row) for row in sm]))
        arrays[arm.method_id] = sm
        meta["entrants"][arm.method_id] = {"rows": int(sm.shape[0]), "pooled_auc": pooled,
                                          "seconds": round(time.time() - t, 1)}
        print(corpus, f"{arm.method_id:22s} rows {sm.shape[0]} pooled {pooled:.4f} {time.time() - t:6.1f}s", flush=True)
    ecod, span = _PrefixECOD(), _OnlineScore("dep-span (online)", _mean_span)
    for p in live.prefixes:
        e, d = ecod.scores(live, p), span.scores(live, p)
        key = f"{int(round(p * 100))}"
        arrays[f"live_ecod_{key}"] = e[None, :]
        arrays[f"live_depspan_{key}"] = d[None, :]
        rr = np.random.RandomState(0)
        arrays[f"live_random_{key}"] = np.stack([rr.rand(len(y)) for _ in range(5)])
        meta["live"][key] = {"ecod_pooled": float(roc_auc_score(y, e)), "depspan_pooled": float(roc_auc_score(y, d)),
                             "random_pooled": float(np.mean([roc_auc_score(y, r) for r in arrays[f"live_random_{key}"]]))}
        print(corpus, "live", key, meta["live"][key], flush=True)
    np.savez_compressed(out / f"unsup_{corpus}{suffix}.npz", **arrays)
    (out / f"unsup_{corpus}{suffix}.json").write_text(json.dumps(firstk.rounded(meta, 6), indent=1) + "\n", encoding="utf-8")
    print("wrote", out / f"unsup_{corpus}{suffix}.npz")


def seed_folder(out: Path, corpus: str) -> Path:
    """Where the per-seed vectors of one corpus live. SWE-Gym vectors sit under the active board's identity,
    so a resumed sweep never reuses, and ``pack`` never labels, vectors scored on another board."""
    folder = out / "pygod_seed"
    if corpus == "swegym":
        from catchbench.swegym_board import swegym_board_identity

        return folder / swegym_board_identity()
    return folder


def one_seed(corpus: str, detector: str, seed: int, out: Path) -> None:
    from catchbench.pygod_extra import AnomalyDAEDetection, CONADDetection, GAANDetection
    from catchbench.detection import PyGODDetection

    folder = seed_folder(out, corpus)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (seed_name(corpus, detector, seed) + ".npy")
    if path.exists():
        print("skip", path.name)
        return
    arm = {"pygod (graph AD)": PyGODDetection, "pygod-conad": CONADDetection,
           "pygod-anomalydae": AnomalyDAEDetection, "pygod-gaan": GAANDetection}[detector]()
    task, _ = firstk.tasks(corpus)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    t = time.time()
    sm = arm.score_matrix(task, seed=seed)
    np.save(path, np.asarray(sm[0], dtype=float))
    print(corpus, detector, seed, round(time.time() - t, 1), "s", flush=True)


def pack(out: Path, corpora=firstk.CORPORA) -> None:
    from catchbench.swegym_board import swegym_board_identity

    for corpus in corpora:
        arrays = {}
        if corpus == "swegym":
            arrays["board_identity"] = np.asarray(swegym_board_identity(), dtype="U64")
        folder = seed_folder(out, corpus)
        for detector in DETECTORS:
            for seed in SEEDS:
                p = folder / (seed_name(corpus, detector, seed) + ".npy")
                if not p.exists():
                    raise SystemExit(f"missing {p.name}; run the sweep first")
                arrays[seed_name(corpus, detector, seed)] = np.load(p)
        np.savez_compressed(out / f"pygod_seed_{corpus}.npz", **arrays)
        print("wrote", out / f"pygod_seed_{corpus}.npz", len(DETECTORS) * len(SEEDS), "vectors")


def sweep(out: Path, jobs: int, detectors, corpora) -> None:
    tasks = [(c, d, s) for c in corpora for d in detectors for s in SEEDS]
    # the slowest first, so the pool finishes together
    order = {"pygod-gaan": 0, "pygod-anomalydae": 1, "pygod-conad": 2, "pygod (graph AD)": 3}
    tasks.sort(key=lambda t: (order[t[1]], t[0], t[2]))
    running: list = []
    done = 0
    while tasks or running:
        while tasks and len(running) < jobs:
            c, d, s = tasks.pop(0)
            cmd = ["nice", "-n", "10", sys.executable, str(Path(__file__).resolve()), "seed", c, d, str(s),
                   "--out", str(out)]
            running.append(subprocess.Popen(cmd))
        time.sleep(1.0)
        for proc in list(running):
            if proc.poll() is not None:
                if proc.returncode != 0:
                    raise SystemExit(f"a seed task failed with exit {proc.returncode}")
                running.remove(proc)
                done += 1
    print("sweep done:", done, "tasks")
    if set(detectors) == set(DETECTORS):
        pack(out, corpora)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("unsup", "seed", "sweep", "pack"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=firstk.scores_dir())
        if name == "unsup":
            p.add_argument("corpus", choices=firstk.CORPORA)
            p.add_argument("--no-pygod", action="store_true")
        if name == "seed":
            p.add_argument("corpus", choices=firstk.CORPORA)
            p.add_argument("detector", choices=DETECTORS)
            p.add_argument("seed", type=int)
        if name == "sweep":
            p.add_argument("--jobs", type=int, default=4)
            p.add_argument("--detectors", nargs="+", choices=DETECTORS, default=list(DETECTORS))
        if name in ("sweep", "pack"):
            p.add_argument("--corpora", nargs="+", choices=firstk.CORPORA, default=list(firstk.CORPORA))
    args = parser.parse_args()
    if args.mode == "unsup":
        unsup(args.corpus, args.out, args.no_pygod)
    elif args.mode == "seed":
        one_seed(args.corpus, args.detector, args.seed, args.out)
    elif args.mode == "sweep":
        sweep(args.out, args.jobs, args.detectors, args.corpora)
    else:
        pack(args.out, args.corpora)
    return 0


if __name__ == "__main__":
    sys.exit(main())
