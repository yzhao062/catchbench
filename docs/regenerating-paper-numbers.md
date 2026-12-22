# Paper: How Manuscript Numbers Are Regenerated and Checked

*[CatchBench: When Can an Agent Failure Be Caught?](https://arxiv.org/abs/2608.22808)* is posted as
arXiv:2608.22808. It carries its own work-in-progress notice: the benchmark is still being extended,
and the numbers on [the boards](boards.md) are the ones the current preprint reports, except on the PRE
board, which scores the 565 configurations this release ships rather than all 1187.

For the additional analyses in the KDD draft, run each module from the repository root with `python -m`. The within-task table uses `paper.paired` for balanced agent directions and `paper.hashmatch` for identical requests. Run `paper.budget` for the alert budget table and `paper.pre_checks.public_pre` for the released configuration table. All four print JSON from saved data.

Nearly every number the manuscript reports is regenerated from this repository, so the code is
checkable against the write-up. The board-derived tables come from `run.py` through
`tools/emit_boards_table.py`; the contrast table from `tools/statistical_tests.py` through
`tools/emit_stats_table.py --contrasts`; the transfer table from `tools/emit_transfer_table.py`; the LIVE prefix
tables from `tools/emit_live_prefix_table.py`; and the remaining reported quantities from
`tools/whoandwhen_split_report.py`,
`tools/pre_merge_judges.py`, `tools/namedvalue_admissibility.py`,
`tools/namedvalue_control_power.py`, `tools/pygod_seed_stability.py`, and
`tools/gold_artifact_diagnostic.py`, and `tools/pre_label_maker_diagnostic.py`. The four
`emit_*` tools take a `--check` flag that exits non-zero and prints the delta when the manuscript is
stale; the other seven print their quantities and are compared by reading. Two of those seven, the
Who&When split report and the PRE label-maker diagnostic, additionally exit non-zero when their own
printed values leave what the paper states. One group of reported values falls outside that
coverage, and the paper's own source table lists it: the Who&When Pro trace count and the AuthBench
task count come from those papers and carry their citations in place. All
of it runs locally rather than in CI, for the reason given under
[The Full Board](full-board.md).

The manuscript scores every SWE-Gym and tau-bench detection and early-warning reader on one fixed set of
five folds (the first-k protocol), not on the board's five seeds of row-level folds. One command
regenerates every block it includes on those numbers, with no model call:
`python tools/emit_firstk_blocks.py --recompute` (it needs `GRADE_DIR`, the cached corpora, and
the `auditable` the package declares). `python tools/emit_firstk_blocks.py --check --paper <dir>` compares the
blocks with a manuscript checkout.
[`data/firstk/README.md`](../data/firstk/README.md) lists the fold file, the saved score vectors, how to
rebuild them, and the tools that regenerate their own block with `--firstk`. The detection and streaming tables in this README use the benchmark runner's own
folds. `catchbench.fold_injection` reads the fold file that `CATCHBENCH_FOLDS` names; a full board
run under it is not part of [the checks in The Full Board](full-board.md#what-each-verification-command-checks).

`run.py` computes the boards from the inputs available to a checkout. A repository commit fixes the
benchmark code, committed PRE artifacts, and cached LLM-judge predictions. It also records immutable
Hugging Face commits for Who&When, SWE-Gym, and tau-bench in `catchbench.corpora`. Before scoring,
the runner verifies that each dataset head still equals its recorded commit, forces GRADE's Hub calls
through that full revision, and verifies the observed fetch or Who&When snapshot metadata. The printed
board header records all three commits. Direct execution of GRADE outside this runner is not covered by
the CatchBench-side pin. The documented setup and both workflows pin the GRADE commit, but the runner
does not verify the sibling checkout's revision at run time, the runner checks only that `auditable`
meets its declared minimum while CI pins its exact version in `.github/ci-constraints.txt`, and the
remaining Python dependencies are not locked.
