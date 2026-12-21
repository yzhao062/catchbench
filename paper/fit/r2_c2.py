"""r2_c2: prompt-only (C2) TF-IDF + L2 logistic regression reader (Task 2).

Fits the exact R2b procedure (cbi_fit.TfidfFeatures + cbi_fit.fit_partitions, 5-fold inner CV over C_GRID)
on C2 text only (=== SYSTEM PROMPT === + === FIRST REQUEST ===, without === EXECUTION RECORD ===),
once per training partition (1 on SWE-Gym, 5 outer folds on tau-bench), and evaluates the resulting
per-run scores against the full-view R2b reader of r2/r2_scores.jsonl at every k and at POST.

Usage (POOLS, TEXTS: the outputs of paper.fit.pools and paper.fit.texts; R2: the output of paper.fit.r2):
    python -m paper.fit.r2_c2 --r5-dir POOLS --r5-texts-dir TEXTS --r2-dir R2 --out-dir D

The board's C2 texts are the fitted texts of the ``C2`` views that ``paper.views.build`` renders.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np  # noqa: E402

KS = (4, 6, 8, 12, 16, 24, 32)
POST = "post"
POINTS = KS + (POST,)
SWEGYM, TAUBENCH = "swegym", "taubench"
SECTION_EXEC = "=== EXECUTION RECORD ==="


def repo_of(run_key: str) -> str:
    return run_key.split("|")[1].split("__")[0]


def _read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return json.loads(f.read())["text"]


def _c2_from_outside_text(text: str) -> str:
    head, sep, _ = text.partition(SECTION_EXEC)
    if not sep:
        raise ValueError("no execution-record marker in outside text")
    return head


def load_board_c2_views(boards):
    """{corpus: {run_key: text}}: the fitted text of every board run's ``C2`` view (``paper.views.build``)."""
    from paper.views.build import iter_requests

    out = {SWEGYM: {}, TAUBENCH: {}}
    for req in iter_requests(boards):
        if req.view == "C2":
            if req.run_key in out[req.corpus]:
                raise ValueError(f"duplicate C2 view {req.corpus} {req.run_key}")
            out[req.corpus][req.run_key] = req.text
    return out, ["paper.views.build"], sum(len(v) for v in out.values())


def load_outside_c2(r5_texts_dir: Path):
    """Load POST outside runs and extract C2 text (before === EXECUTION RECORD ===)."""
    base = Path(r5_texts_dir)
    idx = [json.loads(l) for l in open(base / "r5_texts_index.jsonl", "r", encoding="utf-8")
           if json.loads(l)["k"] == POST]
    paths = [base / "r5_texts" / r["sha256"][:2] / f"{r['sha256']}.json" for r in idx]
    with ThreadPoolExecutor(16) as ex:
        texts = list(ex.map(_read_text, paths))
    for r, t in zip(idx, texts):
        r["text"] = _c2_from_outside_text(t)
    return idx


def build_c2_partitions(boards, folds, c2_views, outside_c2, r5_dir: Path | None = None):
    from paper.fit.cbi_fit import Row, Partition, assert_disjoint

    parts = []
    checks = {"swegym": {}, "taubench": []}

    # ---- SWE-Gym
    board = boards[SWEGYM]
    pool_dir = Path(r5_dir)
    inner = json.loads((pool_dir / "swegym_r5_inner_folds.json").read_text())["assign"]
    draw = json.loads((pool_dir / "swegym_r5_draw.json").read_text())
    sw = [r for r in outside_c2 if r["corpus"] == SWEGYM]
    assert {r["run_key"] for r in sw} == set(draw["keys"]) == set(inner)
    board_keys = set(board.key_strs())
    board_insts = {r.key[1] for r in board.runs}
    board_rid = {r.key[0] for r in board.runs}
    rows = sorted(
        (Row(r["run_key"], r["text"], int(r["label"]), r["source"], r["task_group"], int(inner[r["run_key"]]))
         for r in sw),
        key=lambda r: r.key,
    )
    train_keys = {r.key for r in rows}
    train_groups = {r.group for r in rows}
    sources = {r.source for r in rows}
    assert_disjoint(train_keys, board_keys, train_groups, board_insts, "swegym outside pool vs board")
    assert not (sources & board_rid), "a board run_id is a training source"
    keys = board.key_strs()
    assert set(keys) == set(c2_views[SWEGYM])
    parts.append(Partition(
        SWEGYM, None, {POST: rows}, {POST: [c2_views[SWEGYM][k] for k in keys]},
        {"_score_keys": {POST: keys}, "training_pool": f"once-fit outside pool C2 ({len(rows)} runs)"},
    ))
    checks["swegym"] = {
        "n_training_runs": len(rows),
        "n_board_runs": len(keys),
        "training_keys_in_board": len(train_keys & board_keys),
        "training_instances_in_board": len(train_groups & board_insts),
        "training_sources_that_are_board_run_id": len(sources & board_rid),
    }

    # ---- tau-bench
    board = boards[TAUBENCH]
    outer_ids = folds.outer_ids(board)
    outer_map = folds.outer_by_group(board)
    tb = [r for r in outside_c2 if r["corpus"] == TAUBENCH]
    assert all(r["task_group"] in outer_map for r in tb)
    board_keys = set(board.key_strs())
    assert set(board_keys) == set(c2_views[TAUBENCH])
    for f in range(folds.n_folds):
        imap = folds.inner_by_group(board, f)
        held_groups = {g for g, ff in outer_map.items() if ff == f}
        rows = sorted(
            (Row(r["run_key"], r["text"], int(r["label"]), r["source"], r["task_group"], int(imap[r["task_group"]]))
             for r in tb if outer_map[r["task_group"]] != f),
            key=lambda r: r.key,
        )
        train_keys = {r.key for r in rows}
        train_groups = {r.group for r in rows}
        held_runs = {board.runs[i].key_str for i in range(len(board)) if outer_ids[i] == f}
        assert_disjoint(train_keys, held_runs | board_keys, train_groups, held_groups, f"tau outer fold {f}")
        keys = [board.runs[i].key_str for i in range(len(board)) if outer_ids[i] == f]
        parts.append(Partition(
            TAUBENCH, f, {POST: rows}, {POST: [c2_views[TAUBENCH][k] for k in keys]},
            {"_score_keys": {POST: keys}},
        ))
        checks["taubench"].append({
            "outer_fold": f,
            "n_training_runs": len(rows),
            "n_held_out_board_runs": len(held_runs),
            "n_held_out_tasks": len(held_groups),
            "training_keys_in_heldout_or_board": len(train_keys & (held_runs | board_keys)),
            "training_runs_of_heldout_tasks": len(train_groups & held_groups),
            "n_training_tasks": len(train_groups),
        })
    return parts, checks


def _ci(boot):
    return boot.interval()


def _auc_entry(pb):
    lo, hi = _ci(pb)
    return {"auc": pb.point, "ci_low": lo, "ci_high": hi, "n_undefined": pb.n_undefined,
            "ci_excludes_0_5": bool(lo > 0.5 or hi < 0.5)}


def _diff_entry(d):
    lo, hi = _ci(d)
    return {"diff": d.point, "ci_low": lo, "ci_high": hi, "n_undefined": d.n_undefined,
            "ci_excludes_0": bool(lo > 0 or hi < 0)}


def _rnd(o, nd=6):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _rnd(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_rnd(v, nd) for v in o]
    return o


def main():
    from paper import metrics
    from paper.fit.boards import SWEGYM_BALANCED, SWEGYM_SHARD_ORDER, load_boards, swegym_version
    from paper.fit.cbi_fit import C_GRID, TfidfFeatures, fit_partitions
    from paper.fit.folds import load_folds

    ap = argparse.ArgumentParser()
    ap.add_argument("--board-version", default=None, choices=(SWEGYM_BALANCED,))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--r2-dir", type=Path, required=True)
    ap.add_argument("--r5-dir", type=Path, required=True)
    ap.add_argument("--r5-texts-dir", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()

    version = swegym_version(args.board_version)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r5_dir, r5_texts_dir, r2_dir = args.r5_dir, args.r5_texts_dir, args.r2_dir

    t0 = time.time()
    boards = load_boards(swegym_version=version)
    folds = load_folds(swegym_version=version)
    c2_views, agreed_models, n_c2 = load_board_c2_views(boards)
    outside_c2 = load_outside_c2(r5_texts_dir=r5_texts_dir)
    print(f"loaded {n_c2} board C2 views (models={agreed_models}) and {len(outside_c2)} outside C2 texts "
          f"(board={version}) in {time.time() - t0:.1f}s", flush=True)

    parts, fit_checks = build_c2_partitions(boards, folds, c2_views, outside_c2, r5_dir=r5_dir)
    score_keys = [p.meta.pop("_score_keys") for p in parts]
    t1 = time.time()
    scores, fit_log, _ = fit_partitions(parts, TfidfFeatures, points=[POST], grid=C_GRID, n_jobs=args.n_jobs)
    print(f"fit {len(parts)} C2 partitions in {time.time() - t1:.1f}s", flush=True)

    r2b_c2 = {}
    for pi, p in enumerate(parts):
        assert len(scores[pi][POST]) == len(score_keys[pi][POST])
        for key, s in zip(score_keys[pi][POST], scores[pi][POST]):
            r2b_c2[(p.corpus, key)] = float(s)

    # Write per-run C2 scores
    score_rows = []
    for corpus in (SWEGYM, TAUBENCH):
        board = boards[corpus]
        fold = folds.outer_ids(board)
        for i, run in enumerate(board.runs):
            score_rows.append({
                "corpus": corpus, "run_key": run.key_str, "fold": int(fold[i]),
                "label": int(run.label), "r2b_c2": r2b_c2[(corpus, run.key_str)],
            })
    scores_path = out / "r2_c2_scores.jsonl"
    with open(scores_path, "w", encoding="utf-8") as fh:
        for r in score_rows:
            fh.write(json.dumps(r) + "\n")

    # Load full-view R2b scores and r2_results.json for reproduction check
    r2_full = {}
    for line in open(r2_dir / "r2_scores.jsonl", "r", encoding="utf-8"):
        r = json.loads(line)
        r2_full[(r["corpus"], r["k"], r["run_key"])] = float(r["r2b"])
    r2_stored = json.loads((r2_dir / "r2_results.json").read_text())["results"]

    res = {}
    repro_checks = []
    for corpus in (SWEGYM, TAUBENCH):
        board = boards[corpus]
        draws = metrics.board_draws(board)
        fold_all = folds.outer_ids(board)
        y_all = board.labels()
        repos = np.array([repo_of(r.key_str) for r in board.runs]) if corpus == SWEGYM else None
        models = board.agent_models() if corpus == TAUBENCH else None
        res[corpus] = {"n_boot": draws.n_boot, "seed": draws.seed, "points": {}}
        for k in POINTS:
            idx = np.arange(len(board)) if k == POST else board.active(k)
            keys = [board.runs[i].key_str for i in idx]
            sc = {
                "R2b": np.array([r2_full[(corpus, k, key)] for key in keys], dtype=float),
                "R2b_C2": np.array([r2b_c2[(corpus, key)] for key in keys], dtype=float),
            }
            pt = metrics.Point(idx, y_all[idx], fold_all[idx], sc)
            bt = metrics.bootstrap_point(draws, pt)
            stored_r2b = r2_stored[corpus]["points"][str(k)]["auc"]["R2b"]
            ok_r2b = (abs(bt["R2b"].point - stored_r2b["auc"]) < 1e-5
                      and abs(bt["R2b"].interval()[0] - stored_r2b["ci_low"]) < 1e-5
                      and abs(bt["R2b"].interval()[1] - stored_r2b["ci_high"]) < 1e-5)
            repro_checks.append({"corpus": corpus, "k": k, "R2b_reproduced": ok_r2b})
            assert ok_r2b, f"R2b reproduction failed for {corpus} k={k}"
            ent = {
                "n_runs": int(len(idx)),
                "n_failed": int(y_all[idx].sum()),
                "n_within_fold_pairs": pt.pairs.n_pairs,
                "auc": {n: _auc_entry(bt[n]) for n in ("R2b_C2", "R2b")},
                "diffs": {
                    "R2b-R2b_C2": _diff_entry(metrics.difference(bt["R2b"], bt["R2b_C2"])),
                    "R2b_C2-R2b": _diff_entry(metrics.difference(bt["R2b_C2"], bt["R2b"])),
                },
            }
            if corpus == SWEGYM:
                pr = metrics.Point(idx, y_all[idx], fold_all[idx], sc, group=repos[idx])
                br = metrics.bootstrap_point(draws, pr)
                assert abs(br["R2b_C2"].point - metrics.within_fold_auc(
                    y_all[idx], sc["R2b_C2"], fold_all[idx], group=repos[idx])) < 1e-12
                ent["within_repo"] = {
                    "n_pairs": pr.pairs.n_pairs,
                    "auc": {n: _auc_entry(br[n]) for n in ("R2b_C2", "R2b")},
                    "diffs": {
                        "R2b-R2b_C2": _diff_entry(metrics.difference(br["R2b"], br["R2b_C2"])),
                        "R2b_C2-R2b": _diff_entry(metrics.difference(br["R2b_C2"], br["R2b"])),
                    },
                }
            if corpus == TAUBENCH:
                pg = metrics.Point(idx, y_all[idx], fold_all[idx], sc, group=models[idx])
                bg = metrics.bootstrap_point(draws, pg)
                ent["within_agent_model"] = {
                    "n_pairs": pg.pairs.n_pairs,
                    "auc": {n: _auc_entry(bg[n]) for n in ("R2b_C2", "R2b")},
                    "diffs": {
                        "R2b-R2b_C2": _diff_entry(metrics.difference(bg["R2b"], bg["R2b_C2"])),
                        "R2b_C2-R2b": _diff_entry(metrics.difference(bg["R2b_C2"], bg["R2b"])),
                    },
                }
            res[corpus]["points"][str(k)] = ent

    fit_log_out = {
        "procedure": "cbi_fit.fit_partitions (points=[POST], C2 text only)",
        "agreed_c2_models": agreed_models,
        "partition_leakage": fit_checks,
        "fits": fit_log,
    }
    (out / "r2_c2_fit_log.json").write_text(json.dumps(fit_log_out, indent=1) + "\n", encoding="utf-8")
    payload = {"results": res, "repro_checks": repro_checks, "partition_leakage": fit_checks}
    (out / "r2_c2_results.json").write_text(json.dumps(_rnd(payload), indent=1) + "\n", encoding="utf-8")

    # Markdown report
    def cell(e):
        return f"{e['auc']:.3f} [{e['ci_low']:.3f}, {e['ci_high']:.3f}]"

    def dcell(e):
        mark = "*" if e["ci_excludes_0"] else ""
        return f"{e['diff']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}]{mark}"

    L = ["# R2_C2: Prompt-only (C2) TF-IDF Reader vs Full-View R2b", "",
         "Fit via `cbi_fit.fit_partitions` (`TfidfFeatures(min_df=2, sublinear_tf=True)`, 5-fold inner CV over "
         "`C_GRID`) on C2 text only (system prompt + first request). Evaluated once per run and compared by paired "
         "cluster bootstrap (10,000 draws, seed 20261128) against full-view R2b on active runs at each k and at POST.", ""]
    for corpus, title in ((SWEGYM, "SWE-Gym"), (TAUBENCH, "tau-bench")):
        pts = res[corpus]["points"]
        post_wf = pts[POST]["auc"]["R2b_C2"]
        L += [f"## {title}", "",
              f"Overall C2-only TF-IDF AUC at POST (all {pts[POST]['n_runs']} runs, {pts[POST]['n_within_fold_pairs']} "
              f"within-fold pairs): {cell(post_wf)}."]
        if corpus == SWEGYM:
            post_wr = pts[POST]["within_repo"]["auc"]["R2b_C2"]
            L.append(f"Within-repository at POST ({pts[POST]['within_repo']['n_pairs']} pairs): {cell(post_wr)}.")
        else:
            post_wm = pts[POST]["within_agent_model"]["auc"]["R2b_C2"]
            L.append(f"Within-agent-model at POST ({pts[POST]['within_agent_model']['n_pairs']} pairs): {cell(post_wm)}.")
        L += ["", "### Within-fold AUC and paired difference vs R2b", "",
              "| k | runs (failed) | pairs | R2b_C2 | R2b (full) | R2b - R2b_C2 | R2b_C2 - R2b |",
              "|---|---:|---:|---|---|---|---|"]
        for k in POINTS:
            e = pts[str(k)]
            L.append(f"| {'POST' if k == POST else k} | {e['n_runs']} ({e['n_failed']}) | {e['n_within_fold_pairs']} | "
                     f"{cell(e['auc']['R2b_C2'])} | {cell(e['auc']['R2b'])} | "
                     f"{dcell(e['diffs']['R2b-R2b_C2'])} | {dcell(e['diffs']['R2b_C2-R2b'])} |")
        sub_key = "within_repo" if corpus == SWEGYM else "within_agent_model"
        sub_label = "Within-repository" if corpus == SWEGYM else "Within-agent-model"
        L += ["", f"### {sub_label} AUC and paired difference vs R2b", "",
              "| k | runs (failed) | pairs | R2b_C2 | R2b (full) | R2b - R2b_C2 | R2b_C2 - R2b |",
              "|---|---:|---:|---|---|---|---|"]
        for k in POINTS:
            e = pts[str(k)]
            w = e[sub_key]
            L.append(f"| {'POST' if k == POST else k} | {e['n_runs']} ({e['n_failed']}) | {w['n_pairs']} | "
                     f"{cell(w['auc']['R2b_C2'])} | {cell(w['auc']['R2b'])} | "
                     f"{dcell(w['diffs']['R2b-R2b_C2'])} | {dcell(w['diffs']['R2b_C2-R2b'])} |")
        L.append("")
    L += ["## Fit summary (R2b_C2)", "",
          "| corpus | outer fold | retained sources | retained neg / pos | chosen C | inner log loss | vocab size |",
          "|---|---:|---:|---|---:|---:|---:|"]
    for e in fit_log:
        L.append(f"| {e['corpus']} | {'' if e['outer_fold'] is None else e['outer_fold']} | "
                 f"{e['n_retained_sources']} | {e['retained_neg']} / {e['retained_pos']} | "
                 f"{e['chosen_C']:g} | {e['inner_logloss']:.4f} | {e['final_fit']['vocab_size']} |")
    (out / "r2_c2_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote r2_c2_scores.jsonl, r2_c2_fit_log.json, r2_c2_results.json/.md; "
          f"scores sha256 {hashlib.sha256(scores_path.read_bytes()).hexdigest()[:16]}", flush=True)


if __name__ == "__main__":
    main()
