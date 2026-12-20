"""The first-k protocol: every fold-based number of the SWE-Gym and tau-bench boards on one fixed fold set.

The earlier board scored a supervised reader on five seeds of row-level ``StratifiedKFold`` and a reader
that never sees a label (random, ECOD, the PyOD extras, DOMINANT, GUARDIAN, CONAD, AnomalyDAE, GAAN, the
dependency-span statistic) by one pooled ROC-AUC. The first-k protocol replaces both rules with ONE
assignment of runs to five folds (``data/firstk/folds.json``; tau-bench grouped by task and stratified by
domain, SWE-Gym class-stratified) and one statistic, the within-fold AUC of ``firstk_metrics``:

- a supervised reader fits on four folds and predicts the fifth, once per fixed fold, through
  ``catchbench.fold_injection``;
- a label-free reader fits once on all runs, as before, and its saved score vector is scored by the same
  within-fold pairs, so every entrant of a board is scored alike;
- every interval is the 95% percentile of 10,000 paired cluster-bootstrap draws shared by all entrants
  (``firstk_metrics.board_draws``), so every difference is a paired difference. The intervals condition on
  the saved out-of-fold scores.

``compute_values()`` returns the record that ``tools/firstk_values.py`` writes to
``data/firstk/firstk_values.json`` and that every ``--firstk`` emitter reads. It fits the supervised
entrants with this package's own classes and reads the score vectors of the label-free entrants from
``data/firstk/scores/``, which ``tools/firstk_scores.py`` writes (the PyGOD entrants need ``pygod``, which
the default environment does not carry, and take about eight minutes per corpus). No model is called and
no network is used.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from catchbench import _paths
from catchbench import fold_injection as _fi
from catchbench import firstk_metrics as fm
from catchbench.swegym_board import (
    check_board_identity,
    load_scores_npz,
    swegym_board_identity,
    swegym_board_version,
)

CORPORA = ("swegym", "tau")
FRACS = (25, 50, 75, 100)
PROTOCOL = "first-k folds, within-fold AUC, paired cluster bootstrap"

POST_ORDER = ["random", "size (flat)", "pyod-flatten (ECOD)", "pygod (graph AD)", "guardian (recon-AE)",
              "auditable (size+deps)", "full", "g-safeguard (sup GNN)", "pyod-iforest", "pyod-knn",
              "pyod-lof", "pyod-copod", "pyod-hbos", "pygod-conad", "pygod-anomalydae", "pygod-gaan"]
PYGOD_DETECTORS = ("pygod (graph AD)", "pygod-conad", "pygod-anomalydae", "pygod-gaan")
ARMS4 = ["size (flat)", "auditable (size+deps)", "size (spline)", "size-spline + linear-deps"]
LIVE_METHODS = ["random", "size (flat)", "auditable (size+deps)", "full", "pyod (ECOD)", "dep-span (online)"]
BAR = 0.70  # the early-warning reference line the LIVE bar claims of the statistical record subtract


def data_dir() -> Path:
    return _paths.data_dir("firstk")


def folds_path() -> Path:
    return data_dir() / "folds.json"


def scores_dir() -> Path:
    return data_dir() / "scores"


def values_path() -> Path:
    return data_dir() / "firstk_values.json"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_spec(path: str | os.PathLike | None = None, *, board: str | None = None,
              corpus: str | None = None) -> dict:
    """The fold file; its SWE-Gym board identity is checked unless only another ``corpus`` is read."""
    spec_path = Path(path or folds_path())
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    swegym = spec.get("corpora", {}).get("swegym")
    if isinstance(swegym, dict) and corpus in (None, "swegym"):
        check_board_identity(swegym.get("board_identity"), board=board, source=str(spec_path))
    return spec


def install(path: str | os.PathLike | None = None, *, swegym_board: str | None = None):
    """Activate the shipped fold assignment for every classifier of this process."""
    return _fi.install(path or folds_path(), swegym_board=swegym_board)


def uninstall() -> None:
    _fi.install(None)


def install_for(corpora=CORPORA, *, board: str | None = None) -> dict:
    """Install the shipped folds of ``corpora`` and return the fold file. The SWE-Gym board identity is checked
    only when SWE-Gym is among them; otherwise only the other corpora's folds are installed."""
    if "swegym" in corpora:
        spec = load_spec(board=board)
        install(swegym_board=board)
        return spec
    spec = load_spec(board=board, corpus="tau")
    _fi.install(_fi.FoldAssignment({"n_folds": spec["n_folds"],
                                    "corpora": {c: spec["corpora"][c] for c in corpora}},
                                   str(folds_path())))
    return spec


def load_values(path: str | os.PathLike | None = None) -> dict:
    return json.loads(Path(path or values_path()).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------
# offline tasks
# --------------------------------------------------------------------------------------------------

def use_local_snapshots() -> None:
    """Make GRADE's SWE-Gym loader read the pinned snapshot of the local Hugging Face cache.

    GRADE lists the dataset tree on the Hub before it reads a shard, which fails when the Hub is
    unreachable even though every shard is cached. This reads the same list from the snapshot directory of
    the revision ``catchbench.corpora`` records, so no network is used and no other revision can answer.
    """
    import catchbench._reuse  # noqa: F401  (puts GRADE's experiment modules on the path)
    import agent_graph_swegym as sw
    from huggingface_hub.constants import HF_HUB_CACHE

    from catchbench.corpora import CORPUS_REVISIONS

    revision = next(c for c in CORPUS_REVISIONS if c.name == "SWE-Gym")

    def local_shards():
        snap = Path(HF_HUB_CACHE) / ("datasets--" + sw.REPO.replace("/", "--")) / "snapshots" / revision.revision
        files = sorted(p.relative_to(snap).as_posix() for p in snap.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no cached SWE-Gym shards under {snap}")
        raw = [f for f in files if "raw" in f.lower()]
        return sorted(raw or files)

    sw._shards = local_shards


_TASKS: dict = {}


def tasks(corpus: str, *, board: str | None = None):
    """The POST detection task and the LIVE streaming task of ``corpus``, loaded through this package's own
    loaders and proved to hold the runs of the fold file in its order (labels and step counts)."""
    resolved_board = swegym_board_version(board) if corpus == "swegym" else None
    cache_key = (corpus, resolved_board)
    if cache_key in _TASKS:
        return _TASKS[cache_key]
    from catchbench.detection import PostDetection
    from catchbench.live import LiveStreaming

    use_local_snapshots()
    spec = load_spec(board=resolved_board, corpus=corpus)["corpora"][corpus]
    if corpus == "swegym":
        post = PostDetection(corpus, swegym_board=resolved_board)
        live = LiveStreaming(corpus, swegym_board=resolved_board)
    else:
        post, live = PostDetection(corpus), LiveStreaming(corpus)
    post.setup()
    live.setup()
    labels = np.asarray(spec["labels"], dtype=np.int64)
    for name, task in (("POST", post), ("LIVE", live)):
        if not np.array_equal(np.asarray(task.y, dtype=np.int64), labels):
            raise RuntimeError(f"{corpus} {name}: the loaded labels differ from the fold file, so the folds "
                               f"would be applied to other runs")
    steps = [len(s) for s in live.runs]
    if steps != list(spec["n_steps"]):
        raise RuntimeError(f"{corpus} LIVE: the loaded step counts differ from the fold file")
    _TASKS[cache_key] = (post, live)
    return post, live


# --------------------------------------------------------------------------------------------------
# bootstrap helpers
# --------------------------------------------------------------------------------------------------

class Entrant:
    """One reader: a list of score rows (seed draws) over the runs, in fold-file order."""

    def __init__(self, name: str, rows):
        self.name = name
        self.rows = np.atleast_2d(np.asarray(rows, dtype=float))


def boot_entrants(entrants: list, y, fold, draws) -> dict:
    """Bootstrap every row of every entrant under one set of pairs and draws, then average the rows of
    each entrant: the point is the mean of the row AUCs and the draws are the mean of the row draws."""
    scores, index = {}, {}
    for e in entrants:
        for r, row in enumerate(e.rows):
            key = f"{e.name}#{r}"
            scores[key] = row
            index.setdefault(e.name, []).append(key)
    pt = fm.Point(y, fold, scores)
    boot = fm.bootstrap_point(draws, pt)
    return {name: fm.PointBoot(point=float(np.mean([boot[k].point for k in keys])),
                               draws=np.mean([boot[k].draws for k in keys], axis=0), n_pairs=pt.pairs.n_pairs)
            for name, keys in index.items()}


def summ(pb: "fm.PointBoot") -> dict:
    lo, hi = pb.interval()
    return {"auc": float(pb.point), "ci_low": lo, "ci_high": hi, "half_width": (hi - lo) / 2.0,
            "n_pairs": int(pb.n_pairs), "n_undefined": int(pb.n_undefined)}


def dsumm(d: "fm.Difference") -> dict:
    lo, hi = d.interval()
    return {"diff": float(d.point), "ci_low": lo, "ci_high": hi, "half_width": (hi - lo) / 2.0,
            "n_undefined": int(d.n_undefined), "ci_excludes_0": bool(lo > 0 or hi < 0)}


def oof_rows(oof) -> np.ndarray:
    """One row when every seed gave the same out-of-fold scores (a deterministic arm), else all rows."""
    oof = np.asarray(oof)
    return oof[:1] if np.allclose(oof, oof[0], rtol=0, atol=1e-12) else oof


def rounded(o, nd: int = 12):
    """Round every float of a nested structure, as the values record stores them."""
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return rounded(o.tolist(), nd)
    if isinstance(o, dict):
        return {k: rounded(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rounded(v, nd) for v in o]
    return o


# --------------------------------------------------------------------------------------------------
# the values record
# --------------------------------------------------------------------------------------------------

# The eleven fold-based comparisons of the paper's 41-row table: (claim id, family, label, corpus, A, B, source).
CLAIM_SPEC = (
    ("det.swe.auditable.vs.size", "swegym: auditable (size+deps) vs size (flat)", "swegym",
     "auditable (size+deps)", "size (flat)", "linear"),
    ("det.tau.auditable.vs.size", "tau: auditable (size+deps) vs size (flat)", "tau",
     "auditable (size+deps)", "size (flat)", "linear"),
    ("det.swe.gsafeguard.vs.full", "swegym: g-safeguard (sup GNN) vs full", "swegym",
     "g-safeguard (sup GNN)", "full", "gsafeguard_vs_full"),
    ("det.swe.guardian.vs.ecod", "swegym: guardian (recon-AE) vs pyod-flatten (ECOD)", "swegym",
     "guardian (recon-AE)", "pyod-flatten (ECOD)", "guardian_vs_ecod"),
    ("det.swe.auditable.vs.ecod", "swegym: auditable (size+deps) vs pyod-flatten (ECOD)", "swegym",
     "auditable (size+deps)", "pyod-flatten (ECOD)", "auditable_vs_ecod"),
    ("det.swe.auditable.vs.guardian", "swegym: auditable (size+deps) vs guardian (recon-AE)", "swegym",
     "auditable (size+deps)", "guardian (recon-AE)", "auditable_vs_guardian"),
    ("det.tau.auditable.vs.full", "tau: auditable (size+deps) vs full", "tau",
     "auditable (size+deps)", "full", "auditable_vs_full"),
)
LIVE_CLAIM_SPEC = (
    ("live.swe25.auditable.vs.size", "SWE-Gym 25%: auditable vs size", "auditable (size+deps)", "size (flat)",
     "auditable_vs_size"),
    ("live.swe.25.auditable.vs.ecod", "SWE-Gym 25%: auditable vs ECOD", "auditable (size+deps)", "pyod (ECOD)",
     "auditable_vs_ecod"),
    ("live.swe25.full.vs.auditable (size+deps)", "SWE-Gym 25%: full vs auditable (size+deps)", "full",
     "auditable (size+deps)", "full_vs_auditable"),
    ("live.swe25.full.vs.pyod (ECOD)", "SWE-Gym 25%: full vs pyod (ECOD)", "full", "pyod (ECOD)", "full_vs_ecod"),
)


def compute_values(scores: str | os.PathLike | None = None, log=print, *, board: str | None = None,
                   corpora=CORPORA) -> dict:
    """Recompute every first-k value of the boards. Takes about a minute once the tasks are cached.

    ``corpora`` restricts the computation to some corpora; the claims of the other corpora are left out, and
    ``splice_values`` merges such a partial record into a full one.
    """
    from catchbench.agent_detectors import gsafeguard_oof
    from catchbench.detection import _EstimatorAUC, _linear_estimator
    from catchbench.graph_ad import nx_to_graph
    from catchbench.live_size_audit import live_size_audit_arms, prefix_view, score_arm

    t0 = time.time()
    scores = Path(scores or scores_dir())
    resolved_board = swegym_board_version(board)
    spec = install_for(corpora, board=resolved_board)
    inj = _fi.active()
    res: dict = {"meta": {"protocol": PROTOCOL, "folds_file": "data/firstk/folds.json",
                          "folds_sha256": sha256_of(folds_path()), "seed": fm.SEED, "n_boot": fm.N_BOOT,
                          "post_order": POST_ORDER, "numpy": np.__version__,
                          "swegym_board": resolved_board,
                          "swegym_board_identity": swegym_board_identity(resolved_board)},
                 "post": {}, "live": {}, "claims": {}, "core_contrasts": {}}
    for corpus in corpora:
        post, live = tasks(corpus, board=resolved_board if corpus == "swegym" else None)
        y = np.asarray(post.y)
        fold = inj.fold_ids(y)
        if not np.array_equal(fold, np.asarray(spec["corpora"][corpus]["fold"])):
            raise RuntimeError("the injected folds differ from the fold file")
        draws = fm.board_draws(spec, corpus)
        unsup = load_scores_npz(scores / f"unsup_{corpus}.npz", corpus=corpus, board=resolved_board)

        # ---- POST detection board
        ents: dict = {}
        view100 = prefix_view(live, 1.0)
        arm_objs = {a.method_id: a for a in live_size_audit_arms()}
        arm_objs["full"] = _EstimatorAUC("full", "full", _linear_estimator)
        arm_oof = {}
        for name in ARMS4 + ["full"]:
            sc = score_arm(arm_objs[name], view100)
            arm_oof[name] = oof_rows(np.array(sc["oof_proba"]))
        for name in ("size (flat)", "auditable (size+deps)", "full"):
            ents[name] = Entrant(name, arm_oof[name])
        t = time.time()
        gs = gsafeguard_oof([nx_to_graph(g) for g in post.graphs], y)[0]
        ents["g-safeguard (sup GNN)"] = Entrant("g-safeguard (sup GNN)", gs)
        res["meta"].setdefault("seconds", {})[f"gsafeguard_{corpus}"] = round(time.time() - t, 1)
        for name in POST_ORDER:
            if name not in ents:
                ents[name] = Entrant(name, unsup[name])
        for name in ("size (spline)", "size-spline + linear-deps"):
            ents[name] = Entrant(name, arm_oof[name])
        pb = boot_entrants(list(ents.values()), y, fold, draws)
        post_tab = {}
        for name in POST_ORDER + ["size (spline)", "size-spline + linear-deps"]:
            row = summ(pb[name])
            row["rows"] = int(ents[name].rows.shape[0])
            post_tab[name] = row
        res["post"][corpus] = {"n": int(len(y)), "n_failed": int(y.sum()), "entrants": post_tab}

        def D(a, b):
            return fm.difference(pb[a], pb[b])

        post_d = {
            "linear": D("auditable (size+deps)", "size (flat)"),
            "matched": D("size-spline + linear-deps", "size (spline)"),
            "auditable_vs_full": D("auditable (size+deps)", "full"),
            "gsafeguard_vs_full": D("g-safeguard (sup GNN)", "full"),
            "guardian_vs_ecod": D("guardian (recon-AE)", "pyod-flatten (ECOD)"),
            "auditable_vs_ecod": D("auditable (size+deps)", "pyod-flatten (ECOD)"),
            "auditable_vs_guardian": D("auditable (size+deps)", "guardian (recon-AE)"),
        }
        res["core_contrasts"][corpus] = {k: dsumm(v) for k, v in post_d.items()}
        res["core_contrasts"][corpus]["_a_b"] = {"linear": ["auditable (size+deps)", "size (flat)"],
                                                 "matched": ["size-spline + linear-deps", "size (spline)"]}

        # ---- LIVE prefix fractions
        live_tab: dict = {}
        gains: dict = {}
        curve_d: dict = {}
        for frac in FRACS:
            view = prefix_view(live, frac / 100.0)
            ee: dict = {}
            for name in ARMS4 + ["full"]:
                sc = score_arm(arm_objs[name], view)
                ee[name] = Entrant(name, oof_rows(np.array(sc["oof_proba"])))
            ee["pyod (ECOD)"] = Entrant("pyod (ECOD)", unsup[f"live_ecod_{frac}"])
            ee["dep-span (online)"] = Entrant("dep-span (online)", unsup[f"live_depspan_{frac}"])
            ee["random"] = Entrant("random", unsup[f"live_random_{frac}"])
            lb = boot_entrants(list(ee.values()), y, fold, draws)
            live_tab[str(frac)] = {name: summ(lb[name])
                                   for name in ARMS4 + ["full", "pyod (ECOD)", "dep-span (online)", "random"]}
            line = fm.difference(lb["auditable (size+deps)"], lb["size (flat)"])
            curve = fm.difference(lb["size-spline + linear-deps"], lb["size (spline)"])
            gains[str(frac)] = {"line": dsumm(line), "curve": dsumm(curve), "claims": {
                "full_vs_auditable": dsumm(fm.difference(lb["full"], lb["auditable (size+deps)"])),
                "full_vs_ecod": dsumm(fm.difference(lb["full"], lb["pyod (ECOD)"])),
                "auditable_vs_ecod": dsumm(fm.difference(lb["auditable (size+deps)"], lb["pyod (ECOD)"])),
                "auditable_vs_size": dsumm(line)}}
            curve_d[frac] = curve
        T = fm.difference_of_differences(curve_d[25], curve_d[100])
        res["live"][corpus] = {"fractions": live_tab, "gains": gains, "T_25_minus_100_curve": dsumm(T)}
        log(f"{corpus} done {time.time() - t0:.1f}s")

    # ---- the eleven fold-based comparisons of the 41-row table
    cc, pe = res["core_contrasts"], res["post"]
    for cid, label, corpus, a, b, key in CLAIM_SPEC:
        if corpus not in corpora:
            continue
        dd, tab = cc[corpus][key], pe[corpus]["entrants"]
        res["claims"][cid] = {"family": "post_detection_auc", "label": label, "a_name": a, "b_name": b,
                              "a": tab[a]["auc"], "b": tab[b]["auc"], "diff": dd["diff"], "ci_low": dd["ci_low"],
                              "ci_high": dd["ci_high"], "half_width": dd["half_width"],
                              "ci_excludes_0": dd["ci_excludes_0"]}
    lv = res["live"]["swegym"]["gains"]["25"]["claims"] if "swegym" in corpora else {}
    lf = res["live"]["swegym"]["fractions"]["25"] if "swegym" in corpora else {}
    for cid, label, a, b, key in (LIVE_CLAIM_SPEC if "swegym" in corpora else ()):
        dd = lv[key]
        res["claims"][cid] = {"family": "live_swegym_25_auc", "label": label, "a_name": a, "b_name": b,
                              "a": lf[a]["auc"], "b": lf[b]["auc"], "diff": dd["diff"], "ci_low": dd["ci_low"],
                              "ci_high": dd["ci_high"], "half_width": dd["half_width"],
                              "ci_excludes_0": dd["ci_excludes_0"]}
    res["meta"]["seconds_total"] = round(time.time() - t0, 1)
    return rounded(res, 12)


def splice_values(base: dict, part: dict, corpora) -> dict:
    """Replace the sub-records of ``corpora`` in the full record ``base`` with those of the partial record ``part``.

    Every other sub-record keeps its value and its key order, so the other corpus comes back byte for byte. A
    splice that includes SWE-Gym takes the fold-file digest and the board from ``part``; one that leaves SWE-Gym
    untouched keeps them and requires the same fold file. The recomputed run times come from ``part``. Both
    records must come from the same numpy release, because the spline arms move with it.
    """
    import copy

    if base["meta"].get("numpy") != part["meta"].get("numpy"):
        raise ValueError(f"numpy {part['meta'].get('numpy')} against the record's {base['meta'].get('numpy')}: "
                         f"splice only records from one numpy release")
    out = copy.deepcopy(base)
    for section in ("post", "live", "core_contrasts"):
        for corpus in corpora:
            out[section][corpus] = part[section][corpus]
    prefixes = tuple(p for c in corpora for p in {"swegym": ("det.swe.", "live.swe"), "tau": ("det.tau.",)}[c])
    for cid in list(out["claims"]):
        if cid.startswith(prefixes):
            if cid not in part["claims"]:
                raise ValueError(f"the partial record lacks claim {cid}")
            out["claims"][cid] = part["claims"][cid]
    meta = out["meta"]
    if "swegym" in corpora:
        for key in ("folds_sha256", "swegym_board", "swegym_board_identity"):
            meta[key] = part["meta"][key]
    elif meta["folds_sha256"] != part["meta"]["folds_sha256"]:
        raise ValueError("a splice that leaves SWE-Gym untouched needs the base record's fold file")
    for corpus in corpora:
        key = f"gsafeguard_{corpus}"
        meta.setdefault("seconds", {})[key] = part["meta"]["seconds"][key]
    return out


def write_values(values: dict, path: str | os.PathLike | None = None) -> Path:
    path = Path(path or values_path())
    path.write_text(json.dumps(values, indent=1) + "\n", encoding="utf-8")
    return path
