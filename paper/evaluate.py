"""Evaluate a new auditor with the paper's own evaluator, beside the frontier judges.

    python paper/score_auditor.py paper/examples/length_auditor.py --out length.json.gz
    python -m paper.evaluate length.json.gz --name length
    python -m paper.evaluate                 # the three frontier judges alone

``score_auditor`` writes one score per corpus, view, prefix k, and run, in the layout of
``paper/data/judges/*.json.gz``. This module passes those rows, with the three frontier judges' rows, through
the same code that produced the paper's numbers: ``run_r3.build`` for the within-fold ROC-AUC at each fixed
prefix and on the whole trace (paired cluster bootstrap, 10,000 draws), and ``m2.replay`` for the first alert at
a 5% false-alarm budget on the passed training runs. It prints both and can write them as JSON. No model is
called and no network is used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import m2, run_r3
from .boards import load_boards, load_folds

REFERENCE = ("gpt62sol", "claudeopus55", "gemini4neon")


def first_alerts(judges: dict[str, Path]) -> dict:
    """The M2 replay for each reader: alerted failed and passed runs, pooled over the held-out folds."""
    boards, folds = load_boards(), load_folds()
    out = {}
    for corpus in run_r3.CORPORA:
        board = boards[corpus]
        fold = folds.outer_ids(board)
        out[corpus] = {}
        for name, path in judges.items():
            score = run_r3.load_answers(path)[0]
            delivered, missing = [], 0
            for run in board.runs:
                d = []
                for k in run_r3.KS:
                    if run.n_steps > k:
                        s = score.get((corpus, k, run.key_str))
                        if s is None:
                            missing += 1
                        else:
                            d.append((k, s))
                delivered.append(d)
            if missing:
                out[corpus][name] = {"skipped": f"{missing} grid scores missing"}
                continue
            alert_k, cutoffs = m2.replay(board, fold, delivered, folds.n_folds)
            out[corpus][name] = {"summary": m2.summarize(board, delivered, alert_k), "fold_cutoffs": cutoffs}
    return out


def evaluate(rows: Path, name: str = "auditor", reference=REFERENCE) -> dict:
    taken = set(run_r3.JUDGES) | set(run_r3.BASE) | set(run_r3.REF) | {"R5"}
    if name in taken:
        raise ValueError(f"--name {name!r} is already a judge or reader of the paper; choose another name")
    run_r3._rows.cache_clear()          # a file rescored under the same name in one session is read afresh
    unscored = sum(1 for row in run_r3._rows(Path(rows)) if row[4] is None)
    if unscored:
        raise ValueError(f"{rows}: {unscored} rows have no score (parse_status invalid_score); "
                         "score() must return a finite number for every request")
    judges = {name: Path(rows)}
    judges.update({r: run_r3.JUDGES[r] for r in reference if r != name})
    return {"auc": run_r3.build(judges), "first_alert": first_alerts(judges)}


def reference(names=REFERENCE) -> dict:
    """The frontier judges alone, through the same code: the paper's own fixed-prefix values."""
    judges = {r: run_r3.JUDGES[r] for r in names}
    return {"auc": run_r3.build(judges), "first_alert": first_alerts(judges)}


def report_auc(res: dict, names: list[str]) -> str:
    """The ROC-AUC part of ``report``: one header and one row per prefix, per corpus."""
    lines = []
    for corpus in run_r3.CORPORA:
        lines.append(f"== {corpus}: within-fold ROC-AUC (95% paired bootstrap interval), runs still active at k")
        lines.append("point  " + "  ".join(f"{n:>26s}" for n in names))
        for point, entry in res["auc"][corpus]["points"].items():
            cells = [_cell(entry.get("auc", {}).get(n)) for n in names]
            lines.append(f"{point:>5s}  " + "  ".join(f"{c:>26s}" for c in cells))
    return "\n".join(lines)


def _cell(entry) -> str:
    if not entry:
        return "-"
    return f"{entry['auc']:.3f} [{entry['ci_low']:.3f}, {entry['ci_high']:.3f}]"


def _first_alert_lines(res: dict, corpus: str, names: list[str]) -> list[str]:
    lines = [f"== {corpus}: first alert at a 5% false-alarm budget on passed training runs"]
    for n in names:
        e = res["first_alert"][corpus].get(n, {})
        if "summary" not in e:
            lines.append(f"{n}: {e.get('skipped', 'not scored')}")
            continue
        f, s = e["summary"]["failed"], e["summary"]["successful"]
        lines.append(f"{n}: failed runs alerted {f['n_alerted']}/{f['n_runs']} ({f['fraction_alerted']:.3f}); "
                     f"held-out passed runs alerted {s['n_alerted']}/{s['n_runs']} ({s['fraction_alerted']:.3f})")
    return lines


def report_first_alerts(res: dict, names: list[str]) -> str:
    return "\n".join(line for corpus in run_r3.CORPORA for line in _first_alert_lines(res, corpus, names))


def report(res: dict, names: list[str]) -> str:
    lines = []
    for corpus in run_r3.CORPORA:
        lines.append(f"== {corpus}: within-fold ROC-AUC (95% paired bootstrap interval), runs still active at k")
        lines.append("point  " + "  ".join(f"{n:>26s}" for n in names))
        for point, entry in res["auc"][corpus]["points"].items():
            cells = [_cell(entry.get("auc", {}).get(n)) for n in names]
            lines.append(f"{point:>5s}  " + "  ".join(f"{c:>26s}" for c in cells))
        lines.extend(_first_alert_lines(res, corpus, names))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows", type=Path, nargs="?",
                    help="gzip JSON rows written by paper/score_auditor.py; omit to print the frontier judges alone")
    ap.add_argument("--name", default="auditor")
    ap.add_argument("--json", type=Path, help="also write the full result here")
    args = ap.parse_args(argv)
    if args.rows is None:
        res = reference()
        print(report(res, list(REFERENCE)))
    else:
        res = evaluate(args.rows, args.name)
        print(report(res, [args.name, *REFERENCE]))
    if args.json:
        args.json.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
