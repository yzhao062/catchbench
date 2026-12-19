# Changelog

Notable changes to CatchBench. Board numbers are called out explicitly whenever they move, because
a benchmark that changes a score without saying so is not usable as a reference point.

## 0.1.4 (2026-12-19)

No board number changes. The board still scores on its own folds unless a fold file is installed.

### Added

- **The paper replay.** `python -m paper.replay --check` regenerates, with numpy alone, the seven result
  files behind the paper's fixed-prefix judge results, controls, reader comparisons, and first alerts, and
  compares each byte for byte with `paper/golden/`. `paper/data/` ships the judges' scalar answers it reads.
- **Scoring a new auditor.** `paper/score_auditor.py` renders the 12,843 judge requests from the pinned
  traces without GRADE (the `views` extra) and calls a user's `score(messages)`; `python -m paper.evaluate`
  scores the result beside the frontier judges. `paper/examples/length_auditor.py` is a model-free example.
- **`tools/pre_refetch_verify.py`** re-fetches the PRE task and role text from each record's source and
  checks the rebuilt prompts against the stored hashes.
- **The first-k protocol.** `catchbench.fold_injection` replaces the board's five seeds of row-level
  folds, and the pooled AUC of every reader that never sees a label, with one fixed assignment of five
  folds and the within-fold AUC (`install(path)`, or the file named by `CATCHBENCH_FOLDS`).
  `catchbench.firstk` and `catchbench.firstk_metrics` compute every SWE-Gym and tau-bench value on those
  folds, with one set of 10,000 paired cluster-bootstrap draws; `data/firstk/` ships the fold file, the saved
  score vectors of the readers that never see a label, and the values record.
- **`tools/emit_firstk_blocks.py`** regenerates every manuscript block that rests on those numbers
  (Table 2, the 41-row contrast table, the core contrasts, the LIVE tables, the detection table, the
  Figure 2 data, the board copy the figure scripts read, and the twenty-seed PyGOD record), and
  `--check --paper <dir>` compares them with a manuscript. Each existing emitter takes `--firstk`.
  `tools/firstk_values.py`, `tools/firstk_scores.py`, and `tools/firstk_e1_live.py` write the record, the
  score vectors, and the E1 record.

### Changed

- Cached judge replies keep only the lines their parsers read, with the SHA-256 and length of the full
  reply, so they no longer quote upstream task, role, or trace text. Every board row is unchanged.
- `tests/test_emit_addendum_table.py::test_the_arena_counts_match_the_paper` checks the recorded-comparison
  count the manuscript now prints, and no longer expects an entrant total it dropped. The cross-repository
  checks of Table 2, the board copy, the contrast table, and the LIVE tables compare against the first-k
  blocks.

## 0.1.3 (2026-10-25)

No board number changes. The board is byte for byte the board of 0.1.2.

### Changed

- **The board computes its baselines through `auditable`.** 79 board entries now run through the
  method library `auditable` (0.3.0 or later), by way of the new `catchbench.via_auditable`. Each
  board factory still builds its original entries in their original order, and replaces every
  migrated one with an adapter that asks a library method for the per-sample scores or findings and
  hands them to this repository's evaluation code. Data, labels, splits, protocols and metrics are
  unchanged. The `flag_all`, `flag_none` and `oracle_privilege_diff` PRE rows and the attribution
  random floor stay original.
- **The LLM-judge entries replay their caches through the library.** The library builds each prompt,
  parses each recorded reply, and runs the single-step drivers on the decisions the cache logged.
  Every replay is checked against the cache as it is scored (the named step and ranking, the query
  count, the log headers), and a mismatch raises. The cache checks are the original ones, and
  `regenerate_cache` runs the library's drivers too.
- **The original implementations stay in their modules**, because tools and the committed addendum
  sidecars refer to them by name; the board no longer calls their scoring code.
  `tools/statistical_tests.py` recomputes its PRE predictions from them.
- **Dependency.** `auditable>=0.3.0` (was `>=0.2.0`); the `graph-ad` and `full` extras add
  `auditable[graph-ad]`. CI pins the exact library version in `.github/ci-constraints.txt`.

### Added

- **`tools/board_consumption.py`** checks that the board reads the library: with the original
  scoring cores replaced by functions that raise, the board completes; with the library outputs
  perturbed, every migrated entry changes in every table it appears in and nothing else changes.
  `board.yml` runs it, and `tests/test_via_auditable.py` and `tests/test_via_auditable_graph_ad.py`
  run the same two checks on synthetic tasks.
- **CI.** The graph-ad job installs the pinned GRADE checkout and runs the library's PyGOD checks;
  `tools/check_test_report.py --only` takes several files; the smoke check walks subpackages.

## 0.1.2 (2026-09-13)

No board number changes. Every score reported in the paper and printed by `catchbench --task pre`
is identical to 0.1.1.

### Added

- **Judge addendum records.** Twelve prediction caches and twelve sidecars under
  `data/llm_judge_addendum/`, covering later releases scored on the same 126 Who&When runs and the
  same all-at-once protocol as the published board. These sit outside the frozen arena, add no
  entrant to it, and declare no contrast. The 0.1.1 wheel carried none of them.
- **`examples/add_a_method.py`.** A runnable end-to-end method, scored on the offline PRE board in
  under a second with no key, no corpus download, no GRADE checkout and no torch. It uses the same
  `pre_score` the board calls, and lands below the `flag_all` floor, which is the honest result for
  a keyword rule and the point the example is making.
- **A named-value Gold board**, `gold_v2_namedvalue` on `tau-bench-gold-v2`, with its five-seed
  fixed-margin diagnostic.
- **Project URLs** in the package metadata, so PyPI links to the repository, the paper, the issue
  tracker and this file.

### Fixed

- **A missing GRADE checkout is reported instead of raised.** Running plain `catchbench` after
  installing the 0.1.1 wheel ended in an unhandled `ImportError` traceback and exit 1. It now
  prints one paragraph naming the setup that works, links the README's Full Board section, and
  exits 2. `--task gold-v2` is new in this release rather than repaired: 0.1.1's parser accepted
  only `all` and `pre`, so that argument was an argparse invalid-choice error there. It reports a
  missing checkout the same way, at exit 2.
- **The GRADE checkout is found in the working directory.** Resolution looked only at `GRADE_DIR`
  and the parent of the installed package. The old message asked the reader to clone GRADE to
  `../grade`, beside a repository, which is a real location from a checkout and no location at all
  from a wheel install. Discovery in the working directory is new, and the message now asks for a
  checkout the resolver will actually find.
- **The wheel carries the licence documents its own `NOTICE` cites.** `THIRD_PARTY_LICENSES.md`,
  `ASSET_MANIFEST.json` and `third_party/licenses/` were absent from the 0.1.0 and 0.1.1 wheels
  while the bundled `NOTICE` referred readers to them for the terms on the bundled records.
- **The PRE footer points somewhere useful**, at the new example and at Full Board setup, rather
  than at a command that fails without GRADE.

### Changed

- Two release-inventory tests were added. The existing distribution tests asserted that the PRE
  records are present and the corpora absent, and both passed on a wheel missing every licence
  document and every addendum cache.

## 0.1.1 (2026-08-22)

First wheel to include the PRE records and the `catchbench` console command. The 0.1.0 wheel omitted
both, so `catchbench --task pre` works from a clean install starting here.

## 0.1.0 (2026-08-22)

Initial release.
