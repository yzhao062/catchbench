# The Full Board

Every board, including POST, LIVE, and Gold. Budget about nine minutes and 320 MB on the first run.
Later runs reuse the revision-keyed cache, but every run still re-resolves the three dataset heads
against the Hub and refuses to score if any has moved, so the full board needs network each time.

```bash
git clone https://github.com/yzhao062/catchbench.git
git clone https://github.com/yzhao062/grade.git
git -C grade checkout 3839a57ac165d58a807fce0a3ff38346732ee936   # the pinned commit CI uses
cd catchbench
python -m pip install -e "../grade[experiments]"

# Pinned torch first, then its matching compiled backend. See the note below for why the order
# matters; installing ".[full]" on its own resolves an unpinned torch that pyg-lib has no wheel for.
python -m pip install "torch==2.12.1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install pyg_lib -f https://data.pyg.org/whl/torch-2.12.1+cpu.html

python -m pip install -c .github/ci-constraints.txt -e ".[full]"   # the auditable release CI tests
catchbench
```

The runner reuses GRADE's verified Who&When and SWE-Gym / tau-bench loaders and evaluations, and
computes the migrated baselines, `auditable`'s own among them, through the library's method entry
points (`catchbench.via_auditable`). SWE-Gym and tau-bench download from the Hugging
Face Hub on first run. GRADE is not on PyPI, and its experiment modules are not included in its
wheel, so keep its checkout next to this repository as shown above. Alternatively, set `GRADE_DIR`
to its checkout.

> [!IMPORTANT]
> Why the two pinned lines come before `.[full]`. The `full` extra declares `torch` without a
> version, so on its own pip resolves whatever torch is newest. PyGOD's `NeighborSampler` needs a
> compiled backend matched to your exact PyTorch build, and PyG publishes that index later than
> PyTorch publishes the build, so the newest torch is usually the one pyg-lib has no wheel for.
> Installing the pinned pair first satisfies the `full` extra's unpinned requirement, and pip then
> leaves the working build in place. Both workflows install in this order, and
> `tests/test_workflow_pins.py` holds the two pinned versions equal to each other.
>
> Get the order wrong and the PyGOD rows raise on import rather than scoring. Every other board is
> unaffected, and the heavy dependencies load only when their baselines run. To recover without
> reinstalling everything, rerun the two pinned lines above.

## What Each Verification Command Checks

| Command | What it proves | Needs |
|---|---|---|
| `catchbench --task pre` | The PRE board reproduces, offline | nothing |
| `python tools/ci_smoke.py` | Imports resolve; PRE floors hold | nothing |
| `pytest tests --ignore=tests/canary -q -ra` | Every contract test, with every skip named | GRADE checkout, the graph-AD stack, and `CATCHBENCH_PAPER_DIR` |
| `catchbench` | Every board reproduces | GRADE + corpora + network |
| `python tools/check_board.py` | The board still matches the committed golden | GRADE + corpora |
| `python tools/check_board.py --readme-only` | Every table number is a board cell, and every prose numeral is board-backed or allowed with a reason | nothing |
| `python tools/print_corpus_revisions.py` | The three corpus commits are the pinned ones | network |

The `--readme-only` check is why [the board tables](boards.md) can be trusted: every numeric cell in a README
table is compared against the committed board output, with no tolerance. A hand-typed table value
fails it. Prose numerals are checked too, under a looser rule: each must either equal a golden board cell
at the precision the prose printed, or be claimed by a named `PROSE_NUMBER_ALLOWLIST` entry that
carries its reason. Emphasis is outside its scope: the comparison strips markup, so bolding a
cell cannot be checked by it.

Run the suite with `-ra` rather than plain `-q`. Sixteen contract tests are marked `needs-paper` in
[`tests/expected_tests.txt`](../tests/expected_tests.txt) and skip unless `CATCHBENCH_PAPER_DIR` points
at a checkout of the manuscript repository. Twelve of them hold the manuscript's tables, table
labels and the clauses its captions point at equal to the committed records. The other four hold its
figures equal: one compares the board copy the
manuscript's figure scripts read against the first-k board that `tools/emit_firstk_blocks.py --print board` emits, one runs both figure pipelines' board parsers
over the same board and compares the numbers they extract, because each repository carries its own
copy of that parser, one holds a third parser, the one the manuscript's live panel carries, to
the same board accessor the tables use, and one binds the four outside-the-arena values the
localization panel carries as literals to the addendum caches they were read from. Those four are
the only checks that reach a drawn value, and a figure number outside their reach is unchecked.

**No workflow sets that variable**, because the manuscript repository is not public, so CI does not
currently fail when the paper falls behind the board. That comparison is run locally before a
submission. Plain `-q` reports the sixteen as a bare skip count and never names them, which is the one
way this suite can look complete while the paper-side checks are not running.

The full board comparison is not exact everywhere. The board checker allows an absolute difference of 0.005
for `g-safeguard (sup GNN)` and `pygod-anomalydae` and compares every other row exactly. The current golden
was generated on Linux; the earlier goldens came from a Windows workstation, and on ubuntu CI those two were
the only rows a produced board moved, while a scheduled run that changed a single board line left every other
one byte-exact. `tests/test_board_tolerance.py`
fails if the tolerance widens past the seed variance the paper publishes, if a row never seen to move
is tolerated, or if the list stops matching the two cells the paper names.
