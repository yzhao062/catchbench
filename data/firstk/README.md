# The First-k Protocol and Its Records

Every SWE-Gym and tau-bench detection and early-warning number of the manuscript is scored on one fixed assignment of five folds, with the within-fold AUC, and every interval comes from one set of 10,000 paired cluster-bootstrap draws. This directory holds the fold file, the saved score vectors that no fold changes, the values record computed from them, and the blocks printed from that record. Nothing here calls a model or uses the network.

## What the protocol does

- **Folds.** `folds.json` assigns each run to one of five folds, in the order the POST and LIVE tasks load the runs. tau-bench keeps all four attempts at a task in one fold and stratifies the tasks by domain. SWE-Gym deals runs round-robin within class. The loader of `catchbench.fold_injection` refuses a population whose label vector is not one of the two it holds.
- **Supervised entrants** (the size line, the size line with dependencies, full, the size curve with and without dependencies, G-Safeguard) fit on four folds and predict the fifth, once per fixed fold. A deterministic reader repeats the same fit for each of its five seeds, and the five out-of-fold vectors are identical.
- **Label-free entrants** (random, ECOD, the PyOD extras, DOMINANT, GUARDIAN, CONAD, AnomalyDAE, GAAN, the dependency-span statistic) fit once on all runs, as on the board. Their saved vectors are scored by the same within-fold pairs.
- **AUC.** The sum of credits (1 concordant, 0.5 tied) over the failed-resolved pairs that share a fold, divided by the number of those pairs.
- **Intervals.** 95% percentiles of the paired draws of `catchbench.firstk_metrics`: SWE-Gym resamples runs within class, tau-bench resamples tasks within domain, and one draw set serves every entrant, so every difference is paired. They condition on the saved out-of-fold scores.

## Files

| File | Content | Written by |
|---|---|---|
| `folds.json` | the run-to-fold assignment, run keys, labels, step counts | exported once from the experiment that drew the folds |
| `scores/unsup_<corpus>.npz`, `.json` | score vectors of the label-free entrants and the LIVE prefix scans, with their pooled AUC | `tools/firstk_scores.py unsup <corpus>` |
| `scores/pygod_seed_<corpus>.npz` | one score vector per PyGOD detector and initialization seed (20 seeds) | `tools/firstk_scores.py sweep` |
| `e1_live.json` | per-prefix within-fold AUC of the readers that see only the first k steps, for Table 2's two Early-warning rows | `tools/firstk_e1_live.py <E1 results file>` |
| `layout.json` | the manuscript's prose for its 41-row table (comment, caption, group headers) | copied from the manuscript |
| `firstk_values.json` | every first-k value and interval, the eleven comparisons, the core contrasts, the LIVE gains | `tools/firstk_values.py` |
| `blocks/` | every block of the manuscript printed from the record | `tools/emit_firstk_blocks.py` |

## The one command

```bash
# from the repository root; GRADE_DIR names a GRADE checkout, the corpora come from the pinned local
# Hugging Face snapshots (HF_HUB_OFFLINE=1 is set by the tool), auditable>=0.3.0 and torch are installed
GRADE_DIR=/path/to/grade python tools/emit_firstk_blocks.py --recompute
```

It refits the supervised entrants with this package's own classes (about one minute), rewrites `firstk_values.json`, and writes every block to `blocks/`. The command prints which `catchbench` it imported, because a stale editable install can point at another checkout. To compare the blocks with a manuscript checkout:

```bash
python tools/emit_firstk_blocks.py --check --paper <manuscript directory>
```

Six existing tools regenerate their own block with `--firstk`: `emit_boards_table.py`, `emit_stats_table.py`, `emit_core_contrasts.py`, `emit_live_prefix_table.py`, and `emit_live_size_audit_table.py` print it, and `pygod_seed_stability.py` writes it to `data/firstk/blocks/` or to `--output`. `--firstk --check --paper <dir>` compares just that block.

## Rebuilding the saved score vectors

The vectors change only when a label-free reader or its inputs change. The PyGOD readers need `pygod` (the committed vectors came from pygod 1.1.0, torch 2.12.1, pyod 3.6.7). Their scores can differ between machines: the board printed before the first-k protocol scores AnomalyDAE on tau-bench at 0.490, and the vector committed here, produced on one macOS machine, scores it 0.529 pooled. Rebuild on one machine and keep the vectors and the record that machine produced together.

```bash
python tools/firstk_scores.py unsup swegym        # about eight minutes, nearly all of it GAAN
python tools/firstk_scores.py unsup tau
python tools/firstk_scores.py sweep --jobs 8      # 160 seed tasks of one thread each, then packs the two .npz files
```

`--out <dir>` redirects the files. On the machine that produced the committed vectors, a full rebuild reproduced every vector bit for bit.

## Checks

`tests/test_firstk.py` binds the record to the fold file (by SHA-256), the statistics to a brute-force computation, the blocks to the record, and the record to a fresh fit; the fit skips where GRADE or the cached corpora are absent. With `CATCHBENCH_PAPER_DIR` set, it also compares the blocks with the manuscript.
