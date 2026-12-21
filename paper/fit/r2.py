"""r2: the two surface text readers R2a and R2b on the final texts (no model call).

R2a  one frozen surface property: the count of listed strings in the execution events only.
R2b  TF-IDF + L2 logistic regression fit through ``cbi_fit.py`` (the procedure R5 will use).

Usage (POOLS: the output of paper.fit.pools; TEXTS: the output of paper.fit.texts):
    python -m paper.fit.r2 --r5-dir POOLS --r5-texts-dir TEXTS --out-dir D     # fit, score, report, checks
    python -m paper.fit.r2 ... --fit-only                                      # scores and fit log only

The board's texts are the fitted texts of the ``full`` views that ``paper.views.build`` renders.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STRICT_JSON = Path(__file__).resolve().parents[1] / "data" / "strict_structural.json"
SEED = 20261128
KS = (4, 6, 8, 12, 16, 24, 32)
POST = "post"
POINTS = KS + (POST,)
SWEGYM, TAUBENCH = "swegym", "taubench"

# --------------------------------------------------------------------------------------------
# R2a: frozen before scoring
# --------------------------------------------------------------------------------------------
SECTION_EXEC = "=== EXECUTION RECORD ==="
SECTION_REQUEST = "=== FIRST REQUEST ==="
SECTION_SYSTEM = "=== SYSTEM PROMPT ==="

R2A_PATTERNS = {
    SWEGYM: (r"Traceback", r"Error", r"FAILED", r"Exception", r"exit code [1-9][0-9]*"),
    TAUBENCH: (r"not found", r"unable", r"denied", r"invalid", r"cannot"),
}
_R2A_RE = {c: tuple(re.compile(p, re.IGNORECASE) for p in pats) for c, pats in R2A_PATTERNS.items()}


def exec_part(text: str) -> str:
    """The execution events: the text after the (first) execution-record marker. Raises if the marker
    is absent."""
    head, sep, tail = text.partition(SECTION_EXEC)
    if not sep:
        raise ValueError("no execution-record marker")
    return tail


def r2a_spans(text: str, corpus: str):
    """All matches of the frozen list in the execution part: [(pattern index, start, end)]. Each
    pattern is matched on its own, case-insensitively, left to right without overlapping itself; two
    different patterns may match overlapping spans (only possible for 'cannot' and 'not found' in
    'cannot found'), and each counts."""
    ex = exec_part(text)
    return [(i, m.start(), m.end()) for i, rx in enumerate(_R2A_RE[corpus]) for m in rx.finditer(ex)]


def r2a_count(text: str, corpus: str) -> int:
    """R2a score: the number of matches of the corpus list in the execution events."""
    ex = exec_part(text)
    return sum(len(rx.findall(ex)) for rx in _R2A_RE[corpus])


def has_cross_pattern_overlap(spans) -> bool:
    """True when two matches of different patterns share a character."""
    s = sorted(spans, key=lambda t: (t[1], t[2]))
    for i, a in enumerate(s):
        for b in s[i + 1:]:
            if b[1] >= a[2]:
                break
            if a[0] != b[0]:
                return True
    return False


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------

def _read_text(path: Path) -> str:
    # json.loads keeps carriage returns exactly (a text-mode read of the raw trace would not)
    with open(path, "r", encoding="utf-8", newline="") as f:
        return json.loads(f.read())["text"]


def load_board_views(boards):
    """{corpus: {k: {run_key: text}}}: the fitted text of every board run's ``full`` view (``paper.views.build``)."""
    from paper.views.build import iter_requests

    out, n = {}, 0
    for req in iter_requests(boards):
        if req.view != "full":
            continue
        slot = out.setdefault(req.corpus, {}).setdefault(req.k, {})
        if req.run_key in slot:
            raise ValueError(f"duplicate board view {req.corpus} {req.k} {req.run_key}")
        slot[req.run_key] = req.text
        n += 1
    return out, n


def load_outside(r5_texts_dir: Path):
    base = Path(r5_texts_dir)
    idx = [json.loads(l) for l in open(base / "r5_texts_index.jsonl", "r", encoding="utf-8")]
    paths = [base / "r5_texts" / r["sha256"][:2] / f"{r['sha256']}.json" for r in idx]
    with ThreadPoolExecutor(16) as ex:
        texts = list(ex.map(_read_text, paths))
    for r, t in zip(idx, texts):
        r["text"] = t
    return idx


# --------------------------------------------------------------------------------------------
# R2b partitions
# --------------------------------------------------------------------------------------------

def build_partitions(boards, folds, views, outside, r5_dir: Path | None = None):
    """The R5-matched partitions: one SWE-Gym partition (outside pool, once), five tau-bench ones."""
    import numpy as np
    from paper.fit.cbi_fit import Row, Partition, assert_disjoint

    parts = []
    checks = {"swegym": {}, "taubench": []}

    # ---- SWE-Gym
    board = boards[SWEGYM]
    pool_dir = Path(r5_dir)
    inner = json.loads((pool_dir / "swegym_r5_inner_folds.json").read_text())["assign"]
    draw = json.loads((pool_dir / "swegym_r5_draw.json").read_text())
    sw = [r for r in outside if r["corpus"] == SWEGYM]
    assert {r["run_key"] for r in sw} == set(draw["keys"]) == set(inner), "SWE-Gym index differs from the draw"
    board_keys = set(board.key_strs())
    board_insts = {r.key[1] for r in board.runs}
    board_rid = {r.key[0] for r in board.runs}
    rows_by_k = {k: [] for k in POINTS}
    for r in sw:
        rows_by_k[r["k"]].append(Row(r["run_key"], r["text"], int(r["label"]), r["source"], r["task_group"],
                                     int(inner[r["run_key"]])))
    for k in POINTS:
        rows_by_k[k].sort(key=lambda r: r.key)
    train_keys = {r.key for k in POINTS for r in rows_by_k[k]}
    assert_disjoint(train_keys, board_keys, {r.group for k in POINTS for r in rows_by_k[k]}, board_insts,
                    "swegym outside pool vs board")
    sources = {r.source for k in POINTS for r in rows_by_k[k]}
    assert not (sources & board_rid), "a board run_id is a training source"
    score_items, score_keys = {}, {}
    for k in POINTS:
        idx = list(range(len(board))) if k == POST else list(board.active(k))
        keys = [board.runs[i].key_str for i in idx]
        assert set(keys) == set(views[SWEGYM][k]), f"swegym k={k}: board views differ from the strict rule"
        score_keys[k] = keys
        score_items[k] = [views[SWEGYM][k][key] for key in keys]
    parts.append(Partition(SWEGYM, None, rows_by_k, score_items,
                           {"_score_keys": score_keys,
                                        "training_pool": f"once-fit outside pool ({len(draw['keys'])} runs drawn)"}))
    checks["swegym"] = {"n_training_runs_distinct": len(train_keys), "n_board_runs": len(board_keys),
                        "training_keys_in_board": len(train_keys & board_keys),
                        "training_instances_in_board": len({r.group for k in POINTS for r in rows_by_k[k]} & board_insts),
                        "training_sources_that_are_board_run_id": len(sources & board_rid)}

    # ---- tau-bench
    board = boards[TAUBENCH]
    outer_ids = folds.outer_ids(board)
    outer_map = folds.outer_by_group(board)
    tb = [r for r in outside if r["corpus"] == TAUBENCH]
    assert all(r["task_group"] in outer_map for r in tb), "an outside task is not a board task"
    board_keys = set(board.key_strs())
    for f in range(folds.n_folds):
        imap = folds.inner_by_group(board, f)
        held_groups = {g for g, ff in outer_map.items() if ff == f}
        rows_by_k = {k: [] for k in POINTS}
        n_excluded = {}
        for r in tb:
            if outer_map[r["task_group"]] == f:
                n_excluded[r["k"]] = n_excluded.get(r["k"], 0) + 1
                continue
            rows_by_k[r["k"]].append(Row(r["run_key"], r["text"], int(r["label"]), r["source"], r["task_group"],
                                         int(imap[r["task_group"]])))
        for k in POINTS:
            rows_by_k[k].sort(key=lambda r: r.key)
        train_keys = {r.key for k in POINTS for r in rows_by_k[k]}
        train_groups = {r.group for k in POINTS for r in rows_by_k[k]}
        held_runs = {board.runs[i].key_str for i in range(len(board)) if outer_ids[i] == f}
        assert_disjoint(train_keys, held_runs | board_keys, train_groups, held_groups, f"tau outer fold {f}")
        score_items, score_keys = {}, {}
        for k in POINTS:
            idx = [i for i in (range(len(board)) if k == POST else board.active(k)) if outer_ids[i] == f]
            keys = [board.runs[i].key_str for i in idx]
            assert set(keys) <= set(views[TAUBENCH][k])
            score_keys[k] = keys
            score_items[k] = [views[TAUBENCH][k][key] for key in keys]
        meta = {"_score_keys": score_keys}
        parts.append(Partition(TAUBENCH, f, rows_by_k, score_items, meta))
        checks["taubench"].append({
            "outer_fold": f, "n_training_runs_distinct": len(train_keys), "n_held_out_board_runs": len(held_runs),
            "n_held_out_tasks": len(held_groups),
            "training_keys_in_heldout_or_board": len(train_keys & (held_runs | board_keys)),
            "training_runs_of_heldout_tasks": len(train_groups & held_groups),
            "outside_runs_excluded_for_heldout_tasks_distinct": len({r["run_key"] for r in tb
                                                                     if outer_map[r["task_group"]] == f}),
            "n_training_tasks": len(train_groups)})
    return parts, checks


def run_fit(boards, folds, views, n_jobs, r5_dir: Path | None = None, r5_texts_dir: Path | None = None):
    from paper.fit.cbi_fit import TfidfFeatures, fit_partitions, C_GRID

    t0 = time.time()
    outside = load_outside(r5_texts_dir=r5_texts_dir)
    print(f"loaded {len(outside)} outside texts in {time.time() - t0:.0f}s", flush=True)
    parts, checks = build_partitions(boards, folds, views, outside, r5_dir=r5_dir)
    del outside
    score_keys = [p.meta.pop("_score_keys") for p in parts]
    t0 = time.time()
    scores, log, _ = fit_partitions(parts, TfidfFeatures, grid=C_GRID, n_jobs=n_jobs)
    print(f"fit {len(parts)} partitions x {len(POINTS)} points in {time.time() - t0:.0f}s", flush=True)
    r2b = {}
    for pi, p in enumerate(parts):
        for k in POINTS:
            assert len(scores[pi][k]) == len(score_keys[pi][k])
            for key, s in zip(score_keys[pi][k], scores[pi][k]):
                r2b[(p.corpus, k, key)] = float(s)
    return r2b, log, checks


# --------------------------------------------------------------------------------------------
# Scores file
# --------------------------------------------------------------------------------------------

def write_scores(path, boards, folds, views, r2b):
    rows = []
    for corpus in (SWEGYM, TAUBENCH):
        board = boards[corpus]
        fold = folds.outer_ids(board)
        for k in POINTS:
            for i in (range(len(board)) if k == POST else board.active(k)):
                run = board.runs[i]
                text = views[corpus][k][run.key_str]
                rows.append({"corpus": corpus, "run_key": run.key_str, "k": k, "fold": int(fold[i]),
                             "label": int(run.label), "r2a": r2a_count(text, corpus),
                             "r2b": r2b[(corpus, k, run.key_str)]})
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=False) + "\n")
    return rows


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------
# Report: M1 and M3
# --------------------------------------------------------------------------------------------

READERS = ("R0", "R-dep", "R2a", "R2b")
DIFFS = (("R2a", "R0"), ("R2a", "R-dep"), ("R2b", "R0"), ("R2b", "R-dep"), ("R2b", "R2a"))


def _ci(boot):
    lo, hi = boot.interval()
    return lo, hi


def _auc_entry(pb):
    lo, hi = _ci(pb)
    return {"auc": pb.point, "ci_low": lo, "ci_high": hi, "n_undefined": pb.n_undefined,
            "auc_minus_0_5": pb.point - 0.5, "ci_excludes_0_5": bool(lo > 0.5 or hi < 0.5)}


def _diff_entry(d):
    lo, hi = _ci(d)
    return {"diff": d.point, "ci_low": lo, "ci_high": hi, "n_undefined": d.n_undefined,
            "ci_excludes_0": bool(lo > 0 or hi < 0)}


def _round(o, nd=6):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, nd) for v in o]
    return o


def build_report(boards, folds, rows, strict_json: Path | None = None):
    import numpy as np
    from paper import metrics

    strict_path = Path(strict_json) if strict_json is not None else STRICT_JSON
    struct = json.loads(strict_path.read_text())
    by = {}
    for r in rows:
        by[(r["corpus"], r["k"], r["run_key"])] = r
    res = {}
    align = []
    for corpus in (SWEGYM, TAUBENCH):
        board = boards[corpus]
        draws = metrics.board_draws(board)
        fold_all = folds.outer_ids(board)
        y_all = board.labels()
        models = board.agent_models() if corpus == TAUBENCH else None
        res[corpus] = {"n_boot": draws.n_boot, "seed": draws.seed, "points": {}, "m3_r2a": {}}
        r2a_post = {}
        for k in POINTS:
            sp = struct["corpora"][corpus]["points"][str(k)]
            oof = sp["oof"]
            idx = np.asarray(oof["run_idx"], dtype=np.int64)
            want = np.arange(len(board)) if k == POST else board.active(k)
            ok_idx = bool(np.array_equal(idx, want))
            keys = [board.runs[i].key_str for i in idx]
            ok_keys = keys == list(oof["keys"])
            ok_y = bool(np.array_equal(np.asarray(oof["y"]), y_all[idx]))
            ok_f = bool(np.array_equal(np.asarray(oof["fold"]), fold_all[idx]))
            sc = {"R0": np.asarray(oof["scores"]["R0"], dtype=float), "R-dep": np.asarray(oof["scores"]["R-dep"], dtype=float)}
            sc["R2a"] = np.array([by[(corpus, k, key)]["r2a"] for key in keys], dtype=float)
            sc["R2b"] = np.array([by[(corpus, k, key)]["r2b"] for key in keys], dtype=float)
            assert all(by[(corpus, k, key)]["label"] == y_all[board.index_of(key)] and
                       by[(corpus, k, key)]["fold"] == fold_all[board.index_of(key)] for key in keys)
            point = metrics.Point(idx, y_all[idx], fold_all[idx], sc)
            boot = metrics.bootstrap_point(draws, point)
            # reuse check: the stored R0/R-dep AUC and interval must be reproduced from the stored scores
            r0 = boot["R0"]
            stored = sp["within_fold"]["R0"]
            ok_reuse = bool(abs(r0.point - stored["auc"]) < 1e-12 and abs(r0.interval()[0] - stored["ci_low"]) < 1e-9
                            and abs(r0.interval()[1] - stored["ci_high"]) < 1e-9)
            align.append({"corpus": corpus, "k": k, "run_idx_equals_strict_rule": ok_idx, "keys_equal": ok_keys,
                          "labels_equal": ok_y, "folds_equal": ok_f, "R0_auc_and_ci_reproduced": ok_reuse,
                          "n_runs": int(len(idx))})
            n_fail = int(y_all[idx].sum())
            ent = {"n_runs": int(len(idx)), "n_failed": n_fail, "n_successful": int(len(idx) - n_fail),
                   "failure_rate": n_fail / len(idx), "n_within_fold_pairs": point.pairs.n_pairs,
                   "n_runs_by_fold": [int((fold_all[idx] == f).sum()) for f in range(folds.n_folds)],
                   "auc": {n: _auc_entry(boot[n]) for n in READERS},
                   "diffs": {f"{a}-{b}": _diff_entry(metrics.difference(boot[a], boot[b])) for a, b in DIFFS}}
            if corpus == TAUBENCH:
                pg = metrics.Point(idx, y_all[idx], fold_all[idx], sc, group=models[idx])
                bg = metrics.bootstrap_point(draws, pg)
                ent["within_agent_model"] = {
                    "n_pairs": pg.pairs.n_pairs,
                    "auc": {n: _auc_entry(bg[n]) for n in READERS},
                    "diffs": {f"{a}-{b}": _diff_entry(metrics.difference(bg[a], bg[b])) for a, b in DIFFS}}
                ent["within_agent_model_R0_reproduced"] = bool(
                    abs(bg["R0"].point - sp["within_agent_model"]["R0"]["auc"]) < 1e-12)
            res[corpus]["points"][str(k)] = ent
            if k == POST:
                r2a_post = dict(zip(keys, sc["R2a"]))
        # ---- M3 for R2a: the change from each k to POST on the same surviving runs
        for k in KS:
            idx = board.active(k)
            keys = [board.runs[i].key_str for i in idx]
            sc = {"R2a_at_k": np.array([by[(corpus, k, key)]["r2a"] for key in keys], dtype=float),
                  "R2a_at_post": np.array([by[(corpus, POST, key)]["r2a"] for key in keys], dtype=float)}
            point = metrics.Point(idx, y_all[idx], fold_all[idx], sc)
            boot = metrics.bootstrap_point(draws, point)
            d = metrics.difference(boot["R2a_at_post"], boot["R2a_at_k"])
            res[corpus]["m3_r2a"][str(k)] = {
                "n_runs": int(len(idx)), "n_failed": int(y_all[idx].sum()), "n_within_fold_pairs": point.pairs.n_pairs,
                "auc_at_k": _auc_entry(boot["R2a_at_k"]), "auc_post_same_runs": _auc_entry(boot["R2a_at_post"]),
                "change_post_minus_k": _diff_entry(d)}
    return res, align


def make_checks(boards, folds, views, n_views, rows, fit_checks, align, fit_log, det,
                r5_dir: Path | None = None, version: str | None = None):
    import numpy as np
    from paper.fit.boards import SWEGYM_BALANCED, SWEGYM_SHARD_ORDER

    if version is None or version == SWEGYM_SHARD_ORDER:
        checks = {"board_views_total": n_views, "board_views_total_is_7048": n_views == 7048}
    else:
        checks = {
            "board_version": version,
            "board_views_total": n_views,
            "board_views_total_is_expected": n_views == 7255,
        }
    per = {}
    for corpus in (SWEGYM, TAUBENCH):
        per[corpus] = {str(k): len(views[corpus][k]) for k in POINTS}
    checks["views_per_corpus_and_k"] = per
    checks["views_per_corpus"] = {c: sum(len(views[c][k]) for k in POINTS) for c in per}
    # views equal the strict rule and the scores file holds every view once
    checks["scores_rows"] = len(rows)
    checks["scores_rows_unique"] = len({(r["corpus"], r["k"], r["run_key"]) for r in rows}) == len(rows)
    checks["alignment_with_strict_structural"] = {
        "all_points_aligned": all(a["run_idx_equals_strict_rule"] and a["keys_equal"] and a["labels_equal"] and a["folds_equal"]
                                  for a in align),
        "R0_auc_and_ci_reproduced_all_points": all(a["R0_auc_and_ci_reproduced"] for a in align),
        "detail": align}
    # section markers and R2a text part
    mk = Counter()
    bad = 0
    n_spans_cross = 0
    n_const = 0
    for corpus in (SWEGYM, TAUBENCH):
        for k in POINTS:
            for key, t in views[corpus][k].items():
                c = (t.count(SECTION_SYSTEM), t.count(SECTION_REQUEST), t.count(SECTION_EXEC))
                mk[c] += 1
                if c != (1, 1, 1) or not (t.index(SECTION_SYSTEM) < t.index(SECTION_REQUEST) < t.index(SECTION_EXEC)):
                    bad += 1
                if has_cross_pattern_overlap(r2a_spans(t, corpus)):
                    n_spans_cross += 1
    checks["marker_counts"] = {f"system/request/exec={k}": v for k, v in mk.items()}
    checks["views_with_irregular_markers"] = bad
    checks["views_with_cross_pattern_overlap"] = n_spans_cross
    # no frozen string in the renderer's own constants (labels, markers), so counting on the text after
    # the marker equals counting on the execution events
    consts = ["[earlier events omitted]", "[assistant]", "[user]", "[call: name]", "[result: name]", "[result]",
              "[... 12345 characters omitted ...]", "[rest of the request omitted]"]
    checks["r2a_hits_in_renderer_constants"] = {c: sum(r2a_count(SECTION_EXEC + "\n" + s, c) for s in consts)
                                                for c in (SWEGYM, TAUBENCH)}
    checks["partition_leakage"] = fit_checks
    checks["determinism"] = det
    subs = [e for e in fit_log if e["substituted"] or e["inner_substitutions"]]
    checks["n_fit_log_entries"] = len(fit_log)
    checks["n_substitutions_final"] = sum(1 for e in fit_log if e["substituted"])
    checks["n_substitutions_inner"] = sum(len(e["inner_substitutions"]) for e in fit_log)
    checks["fits_retaining_both_classes"] = all(e["retained_neg"] > 0 and e["retained_pos"] > 0 for e in fit_log)
    # compare the class counts and sources with the G0 enumeration (r5_fit_counts.json)
    pool_dir = Path(r5_dir)
    g0 = json.loads((pool_dir / "r5_fit_counts.json").read_text())["fits"]
    mism = 0
    for e in fit_log:
        k = str(e["k"])
        ref = g0[SWEGYM]["full"][k] if e["corpus"] == SWEGYM else g0[TAUBENCH]["outer"][str(e["outer_fold"])][k]
        if (ref["retained_neg"], ref["retained_pos"], ref["retained_sources"]) != (e["retained_neg"], e["retained_pos"], e["retained_sources"]):
            mism += 1
    checks["fit_counts_mismatching_r5_fit_counts_json"] = mism
    checks["nonconverged_fits"] = {"final": sum(e["final_fit"]["n_nonconverged"] for e in fit_log),
                                   "inner": sum(e["inner_fits_n_nonconverged"] for e in fit_log)}
    checks["max_lbfgs_iterations"] = max(max(e["final_fit"]["max_n_iter"], e["inner_fits_max_n_iter"]) for e in fit_log)
    return checks


def _f(x, nd=3):
    return "nan" if x is None or x != x else f"{x:.{nd}f}"


def _cell(e, nd=3):
    return f"{_f(e['auc'], nd)} [{_f(e['ci_low'], nd)}, {_f(e['ci_high'], nd)}]"


def _dcell(e, nd=3):
    star = "*" if e["ci_excludes_0"] else ""
    return f"{e['diff']:+.{nd}f} [{_f(e['ci_low'], nd)}, {_f(e['ci_high'], nd)}]{star}"


def render_md(res, checks, fit_log):
    L = ["# r2: surface text readers R2a and R2b (M1 and M3)", "",
         "AUC is the within-fold AUC of `cbi.metrics` (failed-successful pairs that share an outer fold, ties at half "
         "credit), strict rule `n_steps > k`; POST is the full trace on all board runs. Intervals: 95% percentile, "
         "10,000 paired draws, seed 20261128 (SWE-Gym: runs within class; tau-bench: tasks within domain). "
         "`*` marks a difference interval that excludes 0; the AUC column is flagged `**` when its interval excludes 0.5. "
         "R0 and R-dep are the scores of `g0/bridge/strict_structural.json`, unrefit.", ""]
    for corpus, label in ((SWEGYM, "SWE-Gym"), (TAUBENCH, "tau-bench")):
        pts = res[corpus]["points"]
        L += [f"## {label}: M1 AUC [95% interval]", "",
              "| k | runs | failed | successful | pairs | R2a | R2b | R0 | R-dep |", "|---|---:|---:|---:|---:|---|---|---|---|"]
        for k in POINTS:
            e = pts[str(k)]
            cells = []
            for n in ("R2a", "R2b", "R0", "R-dep"):
                a = e["auc"][n]
                cells.append(_cell(a) + (" **" if a["ci_excludes_0_5"] else ""))
            L.append(f"| {'POST' if k == POST else k} | {e['n_runs']} | {e['n_failed']} | {e['n_successful']} | "
                     f"{e['n_within_fold_pairs']} | " + " | ".join(cells) + " |")
        L += ["", f"### {label}: paired AUC differences [95% interval]", "",
              "| k | R2a-R0 | R2a-R-dep | R2b-R0 | R2b-R-dep | R2b-R2a |", "|---|---|---|---|---|---|"]
        for k in POINTS:
            e = pts[str(k)]
            L.append(f"| {'POST' if k == POST else k} | " + " | ".join(_dcell(e["diffs"][f"{a}-{b}"]) for a, b in DIFFS) + " |")
        if corpus == TAUBENCH:
            L += ["", "### tau-bench: within-agent-model AUC [95% interval] (pairs share fold and agent model)", "",
                  "| k | pairs | R2a | R2b | R0 | R-dep |", "|---|---:|---|---|---|---|"]
            for k in POINTS:
                w = pts[str(k)]["within_agent_model"]
                L.append(f"| {'POST' if k == POST else k} | {w['n_pairs']} | " +
                         " | ".join(_cell(w["auc"][n]) + (" **" if w["auc"][n]["ci_excludes_0_5"] else "")
                                    for n in ("R2a", "R2b", "R0", "R-dep")) + " |")
            L += ["", "### tau-bench: within-agent-model paired differences", "",
                  "| k | R2a-R0 | R2a-R-dep | R2b-R0 | R2b-R-dep | R2b-R2a |", "|---|---|---|---|---|---|"]
            for k in POINTS:
                w = pts[str(k)]["within_agent_model"]
                L.append(f"| {'POST' if k == POST else k} | " + " | ".join(_dcell(w["diffs"][f"{a}-{b}"]) for a, b in DIFFS) + " |")
        L += ["", f"## {label}: M3 for R2a, change from k to POST on the same surviving runs", "",
              "| k | runs | failed | pairs | R2a at k | R2a at POST (same runs) | change POST minus k |",
              "|---|---:|---:|---:|---|---|---|"]
        for k in KS:
            m = res[corpus]["m3_r2a"][str(k)]
            L.append(f"| {k} | {m['n_runs']} | {m['n_failed']} | {m['n_within_fold_pairs']} | {_cell(m['auc_at_k'])} | "
                     f"{_cell(m['auc_post_same_runs'])} | {_dcell(m['change_post_minus_k'])} |")
        a = pts[POST]["auc"]["R2a"]
        L += ["", f"All-run POST for R2a (reported separately): {_cell(a)} on {pts[POST]['n_runs']} runs "
                  f"({pts[POST]['n_failed']} failed).", ""]
    L += ["## Fit summary (R2b)", "", "| corpus | k | outer fold | retained sources | retained neg / pos | chosen C | inner log loss | substituted |",
          "|---|---|---:|---:|---|---:|---:|---|"]
    for e in fit_log:
        L.append(f"| {e['corpus']} | {e['k']} | {'' if e['outer_fold'] is None else e['outer_fold']} | {e['n_retained_sources']} | "
                 f"{e['retained_neg']} / {e['retained_pos']} | {e['chosen_C']:g} | {e['inner_logloss']:.4f} | "
                 f"{'yes, k=' + str(e['effective_k']) if e['substituted'] else 'no'} |")
    L += ["", "## Checks", "", "```json", json.dumps(_round(checks), indent=1)[:12000], "```", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------

def main():
    from paper.fit.boards import SWEGYM_BALANCED, SWEGYM_SHARD_ORDER, load_boards, swegym_version
    from paper.fit.cbi_fit import C_GRID
    from paper.fit.folds import load_folds

    ap = argparse.ArgumentParser()
    ap.add_argument("--board-version", default=None, choices=(SWEGYM_BALANCED,))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--r5-dir", type=Path, required=True)
    ap.add_argument("--r5-texts-dir", type=Path, required=True)
    ap.add_argument("--strict-json", type=Path, default=None)
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()

    version = swegym_version(args.board_version)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r5_dir, r5_texts_dir, strict_json = args.r5_dir, args.r5_texts_dir, args.strict_json

    t0 = time.time()
    boards = load_boards(swegym_version=version)
    folds = load_folds(swegym_version=version)
    views, n_views = load_board_views(boards)
    print(f"boards ({version}) and {n_views} board views loaded in {time.time() - t0:.0f}s", flush=True)

    if args.report_only:
        rows = [json.loads(l) for l in open(out / "r2_scores.jsonl", "r", encoding="utf-8")]
        fit_log = json.loads((out / "r2_fit_log.json").read_text())["fits"]
        fit_checks = json.loads((out / "r2_fit_log.json").read_text())["partition_leakage"]
    else:
        r2b, fit_log, fit_checks = run_fit(
            boards, folds, views, args.n_jobs, r5_dir=r5_dir, r5_texts_dir=r5_texts_dir
        )
        rows = write_scores(out / "r2_scores.jsonl", boards, folds, views, r2b)
        (out / "r2_fit_log.json").write_text(json.dumps({
            "procedure": "cbi_fit.fit_partitions", "feature_map": "TfidfFeatures(min_df=2, sublinear_tf=True, "
            "lowercase word unigrams, token_pattern (?u)\\b\\w\\w+\\b, L2 norm)",
            "C_grid": [float(c) for c in C_GRID], "solver": "lbfgs, max_iter=2000",
            "inner_loss": "pooled unweighted log loss over the five inner validation folds",
            "partition_leakage": fit_checks, "fits": fit_log}, indent=1) + "\n", encoding="utf-8")
        print(f"scores sha256 {sha256_file(out / 'r2_scores.jsonl')}", flush=True)
    if args.fit_only:
        return

    t0 = time.time()
    res, align = build_report(boards, folds, rows, strict_json=strict_json)
    print(f"report in {time.time() - t0:.0f}s", flush=True)
    det_path = out / "r2_determinism.json"
    det = json.loads(det_path.read_text()) if det_path.exists() else None
    checks = make_checks(
        boards, folds, views, n_views, rows, fit_checks, align, fit_log, det,
        r5_dir=r5_dir, version=version,
    )
    (out / "r2_results.json").write_text(json.dumps(_round({"results": res, "checks": checks}), indent=1) + "\n",
                                         encoding="utf-8")
    (out / "r2_results.md").write_text(render_md(res, checks, fit_log), encoding="utf-8")
    print("wrote r2_results.json, r2_results.md", flush=True)


if __name__ == "__main__":
    main()
