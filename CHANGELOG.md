# Changelog

Notable changes to CatchBench. Board numbers are called out explicitly whenever they move, because
a benchmark that changes a score without saying so is not usable as a reference point.

## Unreleased

Added offline comparisons of attempts at the same task, alert budgets, and released PRE configurations. The [reproduction guide](docs/regenerating-paper-numbers.md) lists the commands. Board scores are unchanged.

## 0.2.1 (2026-12-21)

The PRE board's offline numbers move; no other board number does.

### Changed

- **The release keeps the 56 CatchBench-authored records and ships a third-party PRE record only when
  its declared licence is open and the notice generator retrieved that licence's file.** The open
  licences are MIT, Apache-2.0, GPL-3.0, AGPL-3.0-only, and CC-BY-4.0. The other 622 records are withheld: 524 declare
  `NOASSERTION`, 97 declare an open licence whose pinned file could not be retrieved, and 1 declares
  `BUSL-1.1`. `catchbench --task pre` now scores 565 configurations across four corpora (crewai 66,
  injecagent 340, mcp 103, synthetic 56) instead of 1187 across six, because no n8n or sweagent record
  ships. `flag_all` moves from 0.601 to 0.659 F1 and the held-out judge from 0.695 to 0.808; the judge's
  coverage rises to 1.000, because its five unparsed replies were all on withheld records. Only the PRE
  block of `tests/golden/board.txt` changes, and the PRE tables in `docs/boards/pre-over-privilege.md`
  follow it. The paper's PRE numbers are over all 1187 records and do not change;
  [docs/obtaining-withheld-records.md](docs/obtaining-withheld-records.md) explains how to rebuild the
  withheld records from their sources.
- `data/pre/RELEASE_SPLIT.json` marks every PRE instance id shipped or withheld, with the reason.
  `data/pre/withheld.json` keeps, for each withheld record, its source location (`provenance`), the SHA-256 of the full row,
  its labels with every capability name replaced by the name's SHA-256, and the hash of each declared
  capability name. `tools/emit_pre_release_split.py` writes both files from the full records, and its
  `--check` confirms that the shipped files agree with them. `tools/pre_attach_withheld.py` checks a
  re-harvested row against its hash and attaches its labels.
- Withheld rows are removed from `data/pre/`, the vote and judge caches, and
  `tools/refetch_verify_results.json`. `ASSET_MANIFEST.json` covers what ships, and
  `tools/emit_third_party_notices.py --check` reads the shipped records and the withheld pointers
  together, so the notice files still cover every upstream project.
- **The Who&When traces are MIT-licensed.** Their dataset card declares no licence, but the authors'
  MIT-licensed code repository holds the same traces: each of the 126 pinned traces equals a file of
  `Who&When/Algorithm-Generated/` at commit `b2bae5c5`. `THIRD_PARTY_LICENSES.md`, `NOTICE`, and the
  manifest say so.
- Tests that assert corpus sizes use the shipped counts. The tests of the paper's PRE tables and of
  `paper/pre_checks` skip, naming `docs/obtaining-withheld-records.md`, when the withheld records are
  absent; with the records of 0.2.0 restored they pass, and `tools/emit_pre_tables.py --check` matches
  the paper.
- `tools/pre_harvest_n8n.py` and `tools/pre_harvest_sweagent.py` call `curl` rather than `curl.exe` off
  Windows. `tools/pre_harvest_sweagent.py` reads its instance ids from `data/pre/withheld.json` and writes
  to `data/pre_staging/` by default; the crewai, mcp, n8n, and sweagent harvesters take `--repo`,
  `--server`, `--template-id`, and `--instance-id` to fetch single records.

### Added

- **The PRE source table scores the declaration-order rule.** `tools/emit_pre_tables.py` adds a row for the
  rule that flags every capability after the first declared one, with two paired contrasts per source: the
  rule against flagging everything, and the held-out judge against the rule on the configurations the judge
  parsed. `--order-json` writes these values for the paper's PRE source figure, and `--check` compares that
  file as well as the table. The emitter now produces the one table the paper prints (`tab:pre-source`).
- **Request-only first alerts.** `paper/extra_d.py` replays each frontier judge's request-only score through
  the same first-alert rule, entering it at every measured prefix the run reaches.
  `paper/golden/extra_numbers_d.json` gains the six `<judge>|C2` entries; its other entries are unchanged.
- **Finished-trace and passed-only references for the first alert.** `paper/alert_reference.py` applies the
  first-alert rule of `paper/m2.py` once to each fixed reader's whole-trace score, at the same 5% budget, and
  replays the live rule with cutoffs tried only at the passed calibration runs' scores. It also counts, per
  class, the runs that share each reader's top whole-trace score. `python -m paper.replay --check` now compares
  eight files, the new `paper/golden/alert_reference.json` among them. `m2.replay` gains the keyword arguments
  `ks` and `candidates`, whose defaults give the original rule, so `m2_six_judges.json` is unchanged.
- **The reader fits.** `paper/fit` refits the structural readers, redraws the outside training pools, and refits
  the error-string, TF-IDF, request-classifier, and embedding readers on `paper/data/folds.json`.
  `python -m paper.fit.run` rewrites the reader score files that `paper/data` ships, and `paper.fit.check`
  compares them byte for byte. The embedding reader takes the frozen Qwen3-Embedding-4B vectors as input;
  `paper.fit.embed_manifest` lists the 37,846 texts to embed. The README gives the environment (the `fit` extra
  over conda-forge's scipy) in which every file matches.
- **The published-benchmark readings.** `paper/published` fetches R-Judge, AgentRewardBench, and AgentErrorBench at
  pinned revisions and reruns the length curve on R-Judge, the trivial readers against the fifteen
  AgentRewardBench judges, and the three AgentErrorBench localization rules. Every table equals `golden/`, and
  every file does in the environment the README gives (the `published` extra over conda-forge's scipy).
- **The PRE order and unparsed-reply checks.** `paper/pre_checks` rebuilds the shuffled-declaration `injecagent`
  corpus, rescores the held-out judge's replies on it and on an original-order rerun, and recomputes the three
  treatments of the five unparsed replies. The replies ship as their `NEEDED:` lines with digests, like the
  vote caches under `data/pre/`.
- **The recognition check.** `paper/recognition` recomputes, from the cached Who&When replies, how often each judge
  alerts first at the decisive step, and the paired differences against the second-step rule.

## 0.2.0 (2026-12-20)

The default SWE-Gym board is now the repository-balanced one (below), and the SWE-Gym detection and
early-warning results move with it; three cells of the Who&When localization board move as well. The tau-bench
scores, PRE, Gold, and every other Who&When cell are unchanged. The two declared audit records in `tools/`
(`live_size_control_audit_results.json` and `post_generalization_audit_results.json`, with their preflight
records and tables) stay the one-pass records of the shard-order board.

### Changed

- **The SWE-Gym board is repository-balanced by default (`"balanced"`).** It keeps the 188 resolved runs of
  the same run identifier and draws, in each of the 11 repositories, as many unresolved runs as the
  repository has resolved runs (seed 0; 376 runs, 188 failed). The shard-order board of 0.1.x took its 188
  failed runs from two repositories, so a run's repository predicted its outcome. `CATCHBENCH_SWEGYM_BOARD=shard-order`
  still loads the old board. The fold file (`data/firstk/folds.json`, now carrying the board identity), the
  label-free SWE-Gym score vectors, the twenty-seed PyGOD sweep, the SWE-Gym half of the first-k record, the
  E1 record, every first-k block, the golden board, the README LIVE figure, and the SWE-Gym parts of the
  statistical-tests, detection-audit, and PyGOD seed-stability records are regenerated on it. The tau-bench
  score files, first-k estimates, and golden-board cells are unchanged from 0.1.4.
- **Board numbers that move (golden board, POST SWE-Gym).** size (flat) 0.663 to 0.523, ECOD 0.765 to 0.733,
  DOMINANT 0.547 to 0.780, GUARDIAN 0.767 to 0.575, `auditable` (size+deps) 0.804 to 0.732, full 0.819 to
  0.758, G-Safeguard 0.828 to 0.759, CONAD 0.750 to 0.818, GAAN 0.850 to 0.614. On the first-k folds the
  dependency gain over the size line is +0.206 (it was +0.153) and the gain over the size curve stays
  unresolved (-0.010, it was +0.003). The LIVE SWE-Gym cells move with them. In
  `tools/statistical_tests_results.json` the tau-bench dependency-over-size contrast keeps its estimate and
  interval, and its Holm-adjusted p moves from 0.068 to 0.045, because its family also holds the five
  SWE-Gym detection contrasts. Its run-level test therefore separates while its task-cluster interval still
  contains zero, so the claim stays stated as not separating and is the record's one stated-claim mismatch.
- **The statistical record ranks each supervised fold by the logistic decision function**
  (`supervised_oof`), as GRADE's `cross_val_score` does; the stored out-of-fold probabilities are
  unchanged. Ranking by probability let the sigmoid tie two distinct margins, and the ties fell differently on
  different machines.
- **`tools/firstk_scores.py sweep` and `pack` take `--corpora`, and `tools/firstk_values.py --corpora swegym`
  splices one corpus into the committed record** (`catchbench.firstk.splice_values`), so a SWE-Gym rebuild
  leaves the tau-bench PyGOD vectors and G-Safeguard fit untouched.
- **The paper replay scores the balanced board.** `paper/data/` and `paper/golden/` are rebuilt from the
  experiments' balanced outputs (`tools/export_paper_balanced.py`); `python -m paper.replay --check` regenerates
  all seven golden files byte for byte, and all 13,133 rendered judge requests (12,843 before; the balanced board
  has more active prefixes) match their stored hashes. tau-bench answers, request lengths, and request hashes are
  unchanged. On SWE-Gym the frontier judges' AUC after four steps moves from 0.751 to 0.748 (GPT), 0.777 to
  0.823 (Claude), and 0.720 to 0.769 (Gemini), and their first alerts catch 36, 54, and 49 of 188 failed
  runs (49, 57, and 41 before). `paper/data/historical_refs.json` now holds the five-judge run on the
  balanced board, which the replay's a1b checks compare with on both corpora.
- **First-k claims carry no verdict.** In `data/firstk/blocks/statistical_tests_results.json` each claim
  recomputed on the first-k folds holds its estimate and interval and no test, so it no longer keeps the
  earlier record's expected and observed verdicts and Holm p, which belong to a test on another estimand. Their families carry no correction, the
  record gives the first-k bootstrap seed under `settings.firstk`, and it drops the earlier record's
  task-clustering settings, Holm and clustered-endpoint audit entries, and SWE-Gym splice note. It is no
  longer rounded to nine decimals, so the claims kept from the earlier record keep their values. The record
  declares its own schema, `1.1.0-firstk` (`python tools/emit_firstk_blocks.py --print-schema`).
- **`tools/firstk_values.py --check` compares the board and fold identity**, and a board, label, or fold
  mismatch or an unreadable shipped score archive fails the check instead of reading as an offline skip.
- **The judge-answer exporter stops on a malformed line.** `tools/export_paper_scores.py` names the file and
  line of an answer it cannot parse or that names no corpus or view, where it used to skip it and export a
  shorter cache.
- **The CLI prints its reading notes only on the board they describe.** On `shard-order` the SWE-Gym
  corpus line names the board, and the notes, which quote the balanced board, give way to a one-line notice.
- **`tools/firstk_scores.py` keeps SWE-Gym seed vectors under the board identity**
  (`pygod_seed/<identity>/`), so a resumed sweep or `pack` never reuses vectors scored on the other board.
- **Generated sentences follow the record.** The live-stream caption now says that the interval of size (flat)
  contains 0.5 at every fraction (dep-span is above it after 25%), the arena reading names the PyGOD detector
  with the highest SWE-Gym cell (CONAD), and the board's printed reading lines carry the new SWE-Gym numbers.

### Fixed

- **An all-at-once judge reply that parses to nothing now scores 0.** `parse_prediction` documents
  a complete parsing failure as a miss, but the scorer ranked the resulting all-zero score vector by
  a stable descending sort, so the gold step took credit from its position in the run. Seven
  archived replies are affected: six empty GPT-oss-20B replies and one Mistral-Small reply with no
  parsable step. GPT-oss-20B all-at-once moves from Top-3 0.595 to 0.579 and MRR 0.521 to 0.509,
  and Mistral-Small from MRR 0.363 to 0.362. Top-1, every other judge (the five additional judges
  of the sixteen-judge board included), and the step-by-step and binary-search protocols are
  unchanged. Reported by Sergio Cámara Madrid.

### Added

- **CatchBench-side SWE-Gym board selector (`catchbench.swegym_board`).** Routes all SWE-Gym
  consumers (POST detection, LIVE streaming, Gold, LIVE stale-state, and the post-generalization
  issue overlap) through `load_swegym_runs()` without modifying the pinned GRADE checkout.
  Accepts a `board` argument or `CATCHBENCH_SWEGYM_BOARD` environment variable (`"balanced"`
  by default, the repository-balanced board asserted against the shipped frozen key list
  `data/firstk/swegym_balanced_keys.json`, or `"shard-order"`, reproducing GRADE's
  `agent_graph_swegym.load_runs()`).
- **Stale-file guard (`board_identity`).** Fold files and saved score archives record a
  `board_identity` (SHA-256 of the ordered SWE-Gym run keys). Loading checks that any recorded
  `board_identity` matches the active board, and accepts files without one only on `"shard-order"`
  so 0.1.4 data continues to load while stale files are refused on `"balanced"`. A computation that reads
  no SWE-Gym run (`tools/firstk_values.py --corpora tau`) skips the check and installs the tau-bench folds alone.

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
