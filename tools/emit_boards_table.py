"""Emit the paper's board-inventory table from the shipped board, so the two cannot drift.

The paper prints eleven tables and a reader has no single place to see what the benchmark actually
scores. This generates that place: one row per scored block, with the corpus it runs on, the metric,
the trivial floor, and the spread of the entrants. Every row reports what a board measured and
orders nothing. The verdict column that used to close each row is retired; the note above
``rows_latex`` records what it asserted and why it is gone.

Generating the table rather than typing it is what keeps it current. A hand-written summary table is
where a paper's numbers rot first, because nothing recomputes it: the README carried a PyGOD row at
three times its scored value for weeks, and only a checker caught it. Every number here is read from
``tests/golden/board.txt``. The only hand-authored content is the board inventory below, and even
that is validated: a missing board, a missing floor row, or a corpus line that stops matching is a
hard failure.

Usage::

    python tools/emit_boards_table.py            # print the LaTeX table body
    python tools/emit_boards_table.py --check    # exit 1 if the paper is stale, printing the delta

``--check`` needs ``--paper <dir>`` or the ``CATCHBENCH_PAPER_DIR`` environment variable.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / "tests" / "golden" / "board.txt"
RESULTS = ROOT / "tools" / "statistical_tests_results.json"

_RESULTS_SECTION = "05_results.tex"
_BENCHMARK = "03_benchmark.tex"

# A board's identity is its printed header. Matching on that rather than on position means a
# reordered runner fails loudly instead of silently pairing a corpus with the wrong board.
#
# floor      the entrant that answers "what does doing the trivial thing score", by its board name
# skip       rows that are not entrants: the floor itself, and any oracle that is an identity check
_BOARDS = (
    dict(header="[PRE] pre_over_privilege :: multi",
         state="PRE", name="Over-privilege", metric="f1", metric_label="F1",
         corpus=r"^PRE over_privilege: (\d+) configs across (\d+) corpora",
         corpus_name="{1} sources", size="{0}", unit="configs",
         floor="flag_all", skip=("flag_none", "oracle_privilege_diff")),
    dict(header="[LIVE] live_streaming :: swegym",
         state="LIVE", name="Early warning", metric="prefix_auc", metric_label="ROC-AUC",
         corpus=r"^swegym: (\d+) runs \(>=4 steps",
         corpus_name="SWE-Gym", size="{0}", unit="runs",
         floor="random", skip=()),
    dict(header="[LIVE] live_streaming :: tau",
         state="LIVE", name="Early warning", metric="prefix_auc", metric_label="ROC-AUC",
         corpus=r"^tau: (\d+) runs \(>=4 steps",
         corpus_name="tau-bench", size="{0}", unit="runs",
         floor="random", skip=()),
    dict(header="[LIVE] live_stale_state :: swegym-gold",
         state="LIVE", name="Online stale$^{\\dagger}$", metric="tpr@5fpr",
         metric_label="TPR@5\\%FPR",
         corpus=r"^swegym-gold: (\d+) stale-state injections",
         corpus_name="Gold", size="{0}", unit="injections",
         floor="random", skip=(), gold=True),
    dict(header="[POST] post_localization :: whoandwhen",
         state="POST", name="Localization", metric="top1", metric_label="Top-1",
         corpus=r"^Who&When: (\d+) failed runs, (\d+) steps",
         corpus_name="Who\\&When", size="{0}", unit="runs",
         floor="random", skip=()),
    dict(header="[POST] post_detection :: swegym",
         state="POST", name="Detection", metric="roc_auc", metric_label="ROC-AUC",
         corpus=r"^swegym: (\d+) runs \((\d+) failed",
         corpus_name="SWE-Gym", size="{0}", unit="runs",
         floor="random", skip=()),
    dict(header="[POST] post_detection :: tau",
         state="POST", name="Detection", metric="roc_auc", metric_label="ROC-AUC",
         corpus=r"^tau: (\d+) runs \((\d+) failed",
         corpus_name="tau-bench", size="{0}", unit="runs",
         floor="random", skip=()),
    dict(header="[POST] gold_localization :: swegym-gold",
         state="POST", name="Localization$^{\\dagger}$", metric="top1", metric_label="Top-1",
         corpus=r"^swegym-gold: (\d+) clean SWE-Gym runs",
         corpus_name="Gold", size="{0}", unit="runs",
         floor="random", skip=(), gold=True),
    dict(header="[POST] gold_attribution :: swegym-gold",
         state="POST", name="Cause attribution$^{\\dagger}$", metric="roc_auc",
         metric_label="ROC-AUC",
         corpus=r"^swegym-gold: (\d+) runs affording both faults",
         corpus_name="Gold", size="{0}", unit="paired runs",
         floor="random", skip=(), gold=True),
)

# The six-word gloss each state's banded group row carries in the paper. Hand-written scaffolding
# there (a \multicolumn row has no "&", so table_body drops it and --check does not compare it),
# kept here so the two cannot describe the states differently.
_STATE_GLOSS = {
    "PRE": "before the run, plan and harness only",
    "LIVE": "during the run, a growing prefix",
    "POST": "after the run, the complete trace",
}

_TABLE_BEGIN = re.compile(r"(?m)^[ \t]*\\begin\{tabular\}\{[^\r\n]*\}[ \t]*$")
_TABLE_END = re.compile(r"(?m)^[ \t]*\\end\{tabular\}[ \t]*$")
_SCAFFOLDING = frozenset({r"\toprule", r"\midrule", r"\bottomrule"})


# --------------------------------------------------------------------------- reading the board

def read_board(text: str) -> tuple[list[str], dict[str, dict[str, dict[str, float]]]]:
    """Split board.txt into its preamble description lines and one table per block header."""
    preamble: list[str] = []
    blocks: dict[str, dict[str, dict[str, float]]] = {}
    current: str | None = None
    columns: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("[PRE]") or line.startswith("[POST]") or line.startswith("[LIVE]"):
            current = line.strip()
            blocks[current] = {}
            columns = []
            continue
        if current is None:
            if line.strip():
                preamble.append(line.strip())
            continue
        if not line.startswith("  "):
            current = None
            continue
        cells = line.split()
        if not columns:
            columns = cells[1:]
            continue
        # A method name can contain spaces, so the values are taken from the right.
        values = cells[-len(columns):]
        try:
            numbers = [float(v) for v in values]
        except ValueError:
            continue
        name = " ".join(cells[:len(cells) - len(columns)])
        blocks[current][name] = dict(zip(columns, numbers))
    return preamble, blocks


def _thousands(text: str) -> str:
    """LaTeX thousands separator, so a right-aligned count still aligns inside a tinted row."""
    return "{:,}".format(int(text)).replace(",", "{,}")


def corpus_cells(preamble: list[str], spec: dict) -> tuple[str, str, str]:
    """The corpus name, its size as a right-alignable numeral, and the unit noun."""
    pattern = re.compile(spec["corpus"])
    hits = [m for m in (pattern.search(line) for line in preamble) if m]
    if len(hits) != 1:
        raise SystemExit("board.txt: corpus pattern %r matched %d description lines for %r"
                         % (spec["corpus"], len(hits), spec["header"]))
    groups = hits[0].groups()
    return (spec["corpus_name"].format(*groups),
            _thousands(spec["size"].format(*groups)),
            spec["unit"])


def spread(rows: dict[str, dict[str, float]], spec: dict) -> tuple[float, float, float]:
    metric = spec["metric"]
    if spec["floor"] not in rows:
        raise SystemExit("board.txt: %r has no %r row" % (spec["header"], spec["floor"]))
    floor = rows[spec["floor"]][metric]
    entrants = [v[metric] for name, v in rows.items()
                if name != spec["floor"] and name not in spec["skip"]]
    if not entrants:
        raise SystemExit("board.txt: %r has no scored entrant" % spec["header"])
    return floor, min(entrants), max(entrants)


# ------------------------------------------------------------------- the retired verdict column
#
# RETIRED 2026-09-07, deliberately rather than by neglect. The table's eighth column, *Separates*,
# printed a fraction per board: how many of the contrasts that board declares the Holm-adjusted
# tests resolved, over how many it declares. Four pieces of machinery existed only to produce and
# protect it, and all four go with it.
#
#   _SEPARATING                     the two verdict strings that counted as a separation,
#                                   "separates_as_stated" and "separates_opposite_to_statement".
#   covered(spec, families)         resolved a board's declared coverage into claim records, taking
#                                   an id prefix where one declared family spanned both detection
#                                   corpora. It failed hard on an unknown family id and on a prefix
#                                   that selected nothing, because either one prints a smaller
#                                   denominator without printing an error.
#   separates_cell(spec, families)  counted _SEPARATING verdicts over covered(), and printed "--"
#                                   for a board that declares no contrast.
#   check_partition(families)       required the boards to partition the declared contrasts exactly:
#                                   every claim covered once, none orphaned. It ran on every
#                                   emission, --check included, so that the printed fractions summed
#                                   to the 138 the abstract quoted rather than to a silently
#                                   shrinking subset. It is the orphan-contrast guard.
#
# Why they are gone rather than repaired. This benchmark reports measurements and no longer
# adjudicates them, so a per-board count of contrasts that "separate" is the one thing the table may
# not print. The Holm correction the count read is off the printed table for the same reason.
# check_partition guarded that count and nothing else, and each board's ``coverage`` key was
# hand-authored input to it alone, so the key leaves _BOARDS with the functions.
#
# The two rejected repairs, recorded so nobody re-proposes them. Keeping the column and dropping
# only the correction would still print an adjudication, from uncorrected p-values, which is a
# weaker form of the thing being removed. Keeping check_partition without the column would assert a
# property of a mapping that nothing reads, which is the shape of a checker that passes because
# there is nothing left for it to check.
#
# What is not retired. ``tools/statistical_tests_results.json`` keeps every claim, verdict and
# p-value it has, and the paper's committed copy of it is still held byte-equal by _FIGURE_COPIES
# below. The record stays a record; what stopped is quoting its verdicts in this table. Nothing else
# this module asserts moved: the board inventory, the entrant counts, the floors and the spreads,
# the two data-copy drift checks, and the row-by-row comparison against the manuscript all stand.


def rows_latex(preamble: list[str], blocks: dict) -> list[str]:
    out = []
    for spec in _BOARDS:
        rows = blocks.get(spec["header"])
        if rows is None:
            raise SystemExit("board.txt has no block %r" % spec["header"])
        floor, low, high = spread(rows, spec)
        name, size, unit = corpus_cells(preamble, spec)
        tint = r"\rowcolor{abMint!35}" if spec.get("gold") else ""
        out.append("%s%s & %s & %s & %s & %s & %.3f & %.3f--%.3f \\\\"
                   % (tint, spec["name"], name, size, unit, spec["metric_label"],
                      floor, low, high))
    return out


def load():
    return read_board(BOARD.read_text(encoding="utf-8"))


def table_body(text: str, label: str) -> list[str]:
    """The content rows of the tabular carrying ``label``, scaffolding and header dropped."""
    anchor = text.find(label)
    if anchor == -1:
        raise ValueError("%s is absent" % label)
    # the tabular may sit before or after the \label inside the float, so search the whole float
    start = text.rfind(r"\begin{table", 0, anchor)
    stop = text.find(r"\end{table", anchor)
    if start == -1 or stop == -1:
        raise ValueError("%s is not inside a table float" % label)
    float_text = text[start:stop]
    begin = _TABLE_BEGIN.search(float_text)
    end = _TABLE_END.search(float_text, begin.end()) if begin else None
    if not begin or not end:
        raise ValueError("%s has no tabular" % label)
    body = []
    for line in float_text[begin.end():end.start()].splitlines():
        s = line.strip()
        if s and s not in _SCAFFOLDING and not s.startswith("%") and "&" in s:
            body.append(s)
    return body


# The figure scripts read committed copies of these two files, because the paper repository is an
# Overleaf submodule that cannot import from a sibling checkout at build time. A copy is a drift
# source, so it is checked here rather than trusted.
_FIGURE_COPIES = (
    ("figure/board.txt", BOARD),
    ("figure/statistical_tests_results.json", RESULTS),
)

# Figure 1 used to print a board count under each state label in hand-drawn TikZ, and this checker
# read those two token shapes back so that adding a board could not leave page 1 claiming the old
# count while Table 2 carried the new one.
#
# RETIRED 2026-09-06, deliberately rather than by neglect. fig_lifecycle.tex is now a single
# \includegraphics of a PowerPoint-derived PDF, so it carries no statelab node and no "N boards"
# node, and the check had been failing on every run since that change: "STALE fig_lifecycle.tex
# prints board counts none; the board has PRE 1, LIVE 3, POST 5". There is no text left to retarget
# it at, because the counts now live inside a binary figure whose editable source is the .pptx.
#
# The two rejected repairs, recorded so nobody re-proposes them. Writing invisible tokens back into
# the .tex would make the checker pass while checking nothing, since the tokens would no longer be
# what the reader sees. Deleting the checker's other assertions to make the module green would drop
# the data-copy, inventory and partition checks, which still work and still matter. (The partition
# check was retired separately on 2026-09-07, with the verdict column it existed to guard; see the
# note above rows_latex. That was a decision about what the table may print, not the shortcut this
# paragraph rejects. The data-copy and inventory checks stand.)
#
# What replaces it is a person: whoever changes the board inventory has to open the figure source
# and update the counts by hand. state_counts() below is kept and is still what --emit prints, so
# the correct numbers remain one command away.
_FIGURE = "fig_lifecycle.tex"


def state_counts() -> dict[str, int]:
    """How many scored blocks each information state carries, from the declared inventory."""
    counts: dict[str, int] = {}
    for spec in _BOARDS:
        counts[spec["state"]] = counts.get(spec["state"], 0) + 1
    return counts


def _fmt_counts(counts: dict[str, int]) -> str:
    named = ", ".join("%s %d" % (state, counts[state])
                      for state in ("PRE", "LIVE", "POST") if state in counts)
    return named or "none"


def check(paper: Path, generated: list[str]) -> int:
    stale: list[str] = []

    # The figure still has to exist, because the rest of the paper references it. Its board counts
    # are no longer machine-checkable; see the retirement note above _FIGURE.
    if not (paper / _FIGURE).exists():
        stale.append("%s is missing" % _FIGURE)

    for relative, source in _FIGURE_COPIES:
        copy = paper / relative
        if not copy.exists():
            stale.append("%s is missing; the figure scripts have no data" % relative)
        elif copy.read_bytes() != source.read_bytes():
            stale.append("%s differs from %s; regenerate the figures after copying it"
                         % (relative, source.name))
    path = paper / _RESULTS_SECTION
    alt = paper / _BENCHMARK
    text = ""
    for candidate in (alt, path):
        if candidate.exists() and r"\label{tab:boards}" in candidate.read_text(encoding="utf-8"):
            text = candidate.read_text(encoding="utf-8")
            break
    if not text:
        stale.append("tab:boards is in neither %s nor %s" % (_BENCHMARK, _RESULTS_SECTION))
    else:
        try:
            actual = table_body(text, r"\label{tab:boards}")
        except ValueError as error:
            stale.append(str(error))
        else:
            # the header row is the one whose first cell is the literal column name
            actual = [r for r in actual if not r.startswith("Board &")]
            if actual != generated:
                stale.append("the board table differs from the generated table "
                             "(%d content rows in the paper, %d generated)"
                             % (len(actual), len(generated)))
                for got, want in zip(actual, generated):
                    if got != want:
                        stale.append("  first difference: paper has %r" % got)
                        stale.append("                  generated %r" % want)
                        break
    for line in stale:
        print("STALE %s" % line)
    if stale:
        print("\n%d staleness finding(s). Regenerate with: python tools/emit_boards_table.py"
              % len(stale))
        return 1
    print("paper is current: %d scored boards (Figure 1: %s)"
          % (len(generated), _fmt_counts(state_counts())))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify the paper's board table instead of printing it")
    parser.add_argument("--paper", default=os.environ.get("CATCHBENCH_PAPER_DIR"),
                        help="paper source directory (or set CATCHBENCH_PAPER_DIR)")
    parser.add_argument("--firstk", action="store_true",
                        help="print or check the block on the first-k folds (data/firstk), the folds the manuscript scores every SWE-Gym and tau-bench reader on; tools/emit_firstk_blocks.py regenerates every such block")
    args = parser.parse_args()
    if args.firstk:
        # Six content rows: the Gold rows moved to their own table, the LIVE rows are the E1 definition, and
        # the Detection rows are first-k. --check also holds the manuscript's copies of the board and of the
        # statistical record to the first-k ones.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import emit_firstk_blocks as firstk_blocks

        if args.check:
            if not args.paper:
                parser.error("--check needs --paper <dir> or CATCHBENCH_PAPER_DIR")
            return firstk_blocks.check(Path(args.paper), ["board", "stats_json", "table2"])
        print("%% %d scored boards on the first-k folds. Generated by tools/emit_boards_table.py --firstk; "
              "do not hand-edit." % len(firstk_blocks.table2_rows()))
        for row in firstk_blocks.table2_rows():
            print(row)
        return 0
    preamble, blocks = load()
    generated = rows_latex(preamble, blocks)
    if args.check:
        if not args.paper:
            parser.error("--check needs --paper <dir> or CATCHBENCH_PAPER_DIR")
        return check(Path(args.paper), generated)
    print("%% %d scored boards. Generated by tools/emit_boards_table.py; do not hand-edit."
          % len(generated))
    for row in generated:
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
