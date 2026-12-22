<div align="center">

<!-- logo-family -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/logo-dark.svg">
  <img src="docs/assets/brand/logo.svg" alt="CatchBench" width="350">
</picture>

**When can an agent failure be caught?**

A benchmark that scores auditors of AI agent runs before, during, and after a run, with a trivial reader beside every score.

[![arXiv](https://img.shields.io/badge/status-arXiv%202608.22808-blue.svg)](https://arxiv.org/abs/2608.22808)
[![PyPI](https://img.shields.io/pypi/v/catchbench)](https://pypi.org/project/catchbench/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)
[![Code license](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-1208-brightgreen.svg)](tests/expected_tests.txt)

[Key Takeaways](#key-takeaways-in-one-minute) · [Quickstart](#quickstart) · [Boards](#the-six-scored-boards) · [Reproduce](#reproduce-the-paper) · [Score an Auditor](#score-a-new-auditor) · [Docs](#documentation) · [Cite](#citation)

</div>

CatchBench scores an auditor of an AI agent's run at three information states: PRE, the declared configuration before the run; LIVE, the first k steps during it; and POST, the whole trace after it. Each score sits beside a trivial reader, a rule or model that sees at most one surface property of the record, so a result shows whether the auditor or the record earned it. LIVE and POST read the same runs, so on runs longer than k steps their gap shows what waiting for the end adds.

<img src="assets/catchbench_overview.png" alt="CatchBench overview. PRE reads a declared task and its granted tools, from a separate corpus, and asks whether any permission is excess. LIVE reads the first steps of one recorded coding-agent run and asks whether it will fail. POST reads the whole trace of the same run and asks whether it failed; on a separate corpus it asks which step broke it. Trivial readers (declaration order, run size, second step) are scored beside each board." width="100%">

## Key Takeaways in One Minute

- **On SWE-Gym, run size alone predicts failure on the finished trace and stays near chance after four steps.** A reader that sees nothing but run size scores 0.73 ROC-AUC on the finished traces.
- **Reading to the end helps frontier LLM judges more than four steps do.** On SWE-Gym, the whole trace lifts each frontier judge at every measured prefix, while within a repository the first four steps add no clear gain over the request alone.
- **Judges with a high ROC-AUC can miss most failures under a tight false-alarm budget.** With alerts calibrated on training runs to 5% false alarms, the frontier judges flag at most a third of failed SWE-Gym runs by step 32, and two of them flag about a fifth even from the finished trace.
- **Trivial readers audit the benchmark itself.** Three of them exposed shortcuts in our own boards: the order in which one PRE source declares capabilities, the repository behind each run on the first-drawn SWE-Gym board, and the edit that plants a fault in one Gold set. The same check carries over to published benchmarks: on R-Judge, a length curve fitted to its labels leads GPT-4o on injection records and trails it on other risk records.

We ask audit benchmarks to score the same runs at several points and to report a trivial reader beside every score.

<img src="assets/live_lifecycle.png" alt="ROC-AUC against the number of visible steps k for Claude and a run-size reader, on SWE-Gym (a) and tau-bench (b). On SWE-Gym the whole-trace score of the same runs (dashed) sits above the first-k score (solid) at every prefix; dotted lines read the request alone." width="100%">

*On the same SWE-Gym runs (a), the finished trace (dashed) lifts Claude, the frontier judge with the highest POST score, and the run-size reader above their first-k scores (solid) at every measured prefix; dotted lines read the request alone, and (b) shows tau-bench.*

## Quickstart

The PRE board scores offline from committed records, with no model key, corpus download, GRADE checkout, or torch.

```bash
python -m pip install "catchbench>=0.2.1"
catchbench --task pre        # about a second
```

The run scores eleven rows over the 565 declared agent configurations the release ships, with a per-source breakdown. Its output contains both of these lines:

```text
CatchBench :: PRE board (offline; no GRADE bridge, no corpus download)
PRE over_privilege: 565 configs across 4 corpora {'crewai': 66, 'injecagent': 340, 'mcp': 103, 'synthetic': 56}
```

Read the `flag_all` row first: it is the floor a method must clear to earn its false alarms.

### For Coding Agents

Start with [docs/for-coding-agents.md](docs/for-coding-agents.md), and reproduce the offline PRE board above before attempting broader setup.

## The Six Scored Boards

One task scored on one corpus is a board, and a method scored on a board is an entrant. Entrants range from rule scanners and size models to anomaly and graph detectors, text classifiers, and LLM judges, and methods are compared only within a board. The floor is the score of the trivial entrant: flagging everything at PRE, a random reference elsewhere (chance on the LIVE rows).

| State | Board | Corpus | Size | Metric | Floor |
|---|---|---|---|---|---|
| PRE | Over-privilege | 6 sources | 1,187 configs | F1 | 0.601 |
| LIVE | Early warning | SWE-Gym | 376 runs | ROC-AUC | 0.500 |
| LIVE | Early warning | tau-bench | 660 runs | ROC-AUC | 0.500 |
| POST | Localization | Who&When | 126 runs | Top-1 | 0.119 |
| POST | Detection | SWE-Gym | 376 runs | ROC-AUC | 0.480 |
| POST | Detection | tau-bench | 660 runs | ROC-AUC | 0.497 |

LIVE sizes count runs at k = 4. The paper's PRE board scores 1,187 configurations; the release ships 565 of them, the 56 CatchBench-authored records and the 509 whose declared license is open and whose license file was retrieved, and there the `flag_all` floor is 0.659. [docs/obtaining-withheld-records.md](docs/obtaining-withheld-records.md) explains how to rebuild the other 622 from their sources. Three Gold boards plant a known fault in a real run and are kept as mechanism diagnostics; on the file-level one, a broken-predecessor check ranks every planted fault first. Per-board tables, interpretation, and limits are in [docs/boards.md](docs/boards.md).

### Trivial Readers Beside the Methods

<img src="assets/board_shortcuts.png" alt="Three panels. (a) On one PRE source, a rule that flags every capability after the first scores perfect F1 as released and far less after shuffling, while the LLM judge stays near perfect. (b) The first SWE-Gym draw took all of its failed runs from two repositories, and the redraw balances every repository. (c) In file-level Gold, a broken-predecessor check ranks every planted fault first, while the dependency anomaly detector ranks far fewer first." width="100%">

*Three trivial readers exposed three shortcuts in our boards: declaration order, the repository, and the planting edit.*

Selected rows from the paper's trivial-reader tables. The reader scores above the compared method on the first four rows and below it on the last two.

| Board (Metric) | Trivial Reader | Score | Compared Method | Score |
|---|---|---|---|---|
| PRE, injecagent (F1) | declaration order | 1.000 | held-out LLM judge | 0.990 |
| LIVE, SWE-Gym first draw, 4 steps (ROC-AUC) | repository | 0.849 | claude-opus-5.5 | 0.777 |
| POST, Gold file-level (Top-1) | broken predecessor | 1.000 | dependency anomaly | 0.309 |
| R-Judge, injection records (F1, %) | input-length curve | 78.7 | GPT-4o | 72.19 |
| POST, Who&When (Top-1) | second-step rule | 0.270 | GPT-5.5 | 0.452 |
| AgentRewardBench (F1, %) | input-length curve | 61.5 | GPT-4o-mini | 66.7 |

## Reproduce the Paper

The paper replay needs no API key and makes no model call.

### Replay the Paper

The paper's fixed-prefix LIVE results and first alerts replay from the saved judge answers in `paper/data/` with numpy alone, without a model call, a download, or a GRADE checkout. From a clone of this repository:

```bash
git clone https://github.com/yzhao062/catchbench.git
cd catchbench
python -m pip install numpy
python -m paper.replay --check     # about a minute; ends with "all eight files identical"
```

The command regenerates the eight result files behind the paper's fixed-prefix judge results, request-only and end-removed controls, repository-reader and request-classifier comparisons, and first alerts with their finished-trace reference, and compares each byte for byte with `paper/golden/`. The six `controls: skipping .../C1` lines it prints are expected: the frontier judges were not run on that control view. `python -m paper.evaluate` with no file prints the frontier judges' readings behind the LIVE findings. Details are in [docs/paper-replay.md](docs/paper-replay.md).

### Compare Attempts, Alert Budgets, and Released Configurations

From the repository root, run these offline analyses with the saved scores and replies.

```bash
python -m pip install -e .
python -m paper.paired > paired.json
python -m paper.hashmatch > hashmatch.json
python -m paper.budget > budget.json
python -m paper.pre_checks.public_pre > public_pre.json
```

The KDD draft's within-task table uses `paired` to balance which agent failed and `hashmatch` to compare runs with identical requests. For the alert table, `budget` recalibrates five false-alarm budgets and checks the original counts. `public_pre` supplies the released PRE table. It can separate real configurations from construction checks and replay the cached order experiment.

### Other Reproduction Packages

Four packages beside the replay rerun the fits and readings behind the other results. Each has a README that names its commands and pinned inputs, and each compares its outputs byte for byte with stored reference files.

| Package | What it reruns |
|---|---|
| [`paper/fit/`](paper/fit/README.md) | the fits of the trained and structural readers whose scores `paper/data/` holds |
| [`paper/published/`](paper/published/README.md) | the readings of R-Judge, AgentRewardBench, and AgentErrorBench |
| [`paper/pre_checks/`](paper/pre_checks/README.md) | the PRE declaration-order and unparsed-reply checks |
| [`paper/recognition/`](paper/recognition/README.md) | the Who&When recognition counts |

### The Full Board

The POST, LIVE, and Gold boards need a GRADE checkout, optional dependencies, and a one-time corpus download, about nine minutes in all. Setup and verification are in [docs/full-board.md](docs/full-board.md). Plain `catchbench` prints every board once they are in place, and scores detection on its own five seeds of folds, so its two detection floors read 0.483 and 0.498 against the 0.480 and 0.497 above.

## Score a New Auditor

To score a new auditor on exactly the requests the paper's judges read, write a Python file that defines `score(messages) -> float`, where a higher score means the run is more likely to fail. `paper/examples/length_auditor.py`, which scores a request by its length, is a model-free example. From a clone of this repository (see [Replay the Paper](#replay-the-paper)):

```bash
python -m pip install -c .github/ci-constraints.txt -e ".[views]"
python paper/score_auditor.py paper/examples/length_auditor.py --out length.json.gz
python -m paper.evaluate length.json.gz --name length
```

The first run fetches the board runs and four tokenizers from Hugging Face at pinned revisions (about 400 MB); with the files cached, the length example takes about half a minute. `paper.evaluate` then scores the auditor with the paper's own evaluator beside the three frontier judges: within-fold ROC-AUC at each prefix and on the whole trace, and the first alert at a 5% false-alarm budget set on passed training runs.

A method plugs into a board through a fixed interface: one scenario is one `Task`, a `Method` scores a `Task`, and `RunPipeline` runs every valid `(Task, Method)` pair and prints the leaderboard. A new entry is one small class:

```python
class MyDetector:
    method_id = "my-detector"
    supports = {"post_detection"}          # the task_ids it runs on

    def evaluate(self, task):
        task.setup()                        # loads the corpus once
        scores = my_model(task.layers["flat"])
        return {"roc_auc": roc_auc(task.y, scores)}
```

The class shows the shape, and `my_model` and `roc_auc` stand in for whatever you are scoring. [`examples/add_a_method.py`](examples/add_a_method.py) is a version that runs offline in under a second, and [`CONTRIBUTING.md`](CONTRIBUTING.md) covers task IDs, registration, and held-out scoring:

```bash
python examples/add_a_method.py      # from a clone; also runs against an installed release
```

Most baselines on the boards run through the method library [`auditable`](https://github.com/yzhao062/auditable); this repository provides the tasks, data, labels, protocols, and comparisons.

## Data and Licenses

- **Code.** MIT ([`LICENSE`](LICENSE)). The 56 authored synthetic PRE records fall under the same license.
- **Records.** The repository holds the PRE derived records ([`data/pre/`](data/pre/), with label-quality notes in [`LABEL_QUALITY.md`](data/pre/LABEL_QUALITY.md)), the first-k folds and saved scores ([`data/firstk/`](data/firstk/)), and cached judge predictions ([`data/llm_judge/`](data/llm_judge/), [`data/llm_judge_addendum/`](data/llm_judge_addendum/)). Released PRE records replace task and role text with scanner tokens. The raw Who&When, SWE-Gym, and tau-bench traces stay at their upstream sources, which the loaders fetch at pinned Hugging Face revisions.
- **Terms.** The repository ships only the 56 CatchBench-authored PRE records and the third-party records whose declared license is open and whose license file was retrieved, each with its source's license declaration. The other 622 records are listed with their sources, a hash of each record, and hashed labels in [`data/pre/withheld.json`](data/pre/withheld.json). [`ASSET_MANIFEST.json`](ASSET_MANIFEST.json) lists the path, source, and declared license of each committed derived-data artifact, and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and [`NOTICE`](NOTICE) carry the third-party notices and license texts, with a December 2026 re-check of the records that declare none. [docs/licensing.md](docs/licensing.md) gives the full account.

## Repository Layout

| Path | What it holds |
|---|---|
| `src/catchbench/` | the package: tasks, methods, scoring, and the `catchbench` command |
| `paper/` | the paper's replay, evaluator, auditor scorer, saved judge answers, and golden files |
| `data/` | PRE records, cached judge predictions, and first-k folds and scores |
| `tests/` | contract tests and `golden/board.txt`, the golden output of plain `catchbench` |
| `tools/` | scripts that regenerate the paper's tables and check the release |
| `examples/` | `add_a_method.py`, a runnable new entrant |
| `docs/` | guides and per-board details; see [Documentation](#documentation) |
| `assets/` | figures for this README and the docs pages |
| `third_party/` | license texts for third-party records |
| `run.py` | source-checkout wrapper for the `catchbench` command |

## Documentation

[docs/README.md](docs/README.md) indexes every page below.

| Page | What it holds |
|---|---|
| [docs/information-states.md](docs/information-states.md) | why three states, the dataset, and the full task list |
| [docs/boards.md](docs/boards.md) | per-board tables, interpretation, and limits |
| [docs/offline-quickstart.md](docs/offline-quickstart.md) | the offline PRE board in detail |
| [docs/paper-replay.md](docs/paper-replay.md) | the replay, `paper.evaluate` output, and the PRE re-fetch check |
| [docs/full-board.md](docs/full-board.md) | install and verification for the POST, LIVE, and Gold boards |
| [docs/add-a-method.md](docs/add-a-method.md) | the `Task` and `Method` contract |
| [docs/for-coding-agents.md](docs/for-coding-agents.md) | entry steps for coding agents |
| [docs/regenerating-paper-numbers.md](docs/regenerating-paper-numbers.md) | which tools regenerate each number in the paper |
| [docs/swegym-board-selector.md](docs/swegym-board-selector.md) | the balanced and shard-order SWE-Gym boards |
| [docs/release-scope.md](docs/release-scope.md) | what the release ships and hosts |
| [docs/licensing.md](docs/licensing.md) | licensing of distributed records and cached outputs |
| [docs/obtaining-withheld-records.md](docs/obtaining-withheld-records.md) | rebuilding the 622 PRE records the release withholds |
| [docs/related-benchmarks.md](docs/related-benchmarks.md) | how CatchBench compares with earlier benchmarks |
| [docs/auditable-relationship.md](docs/auditable-relationship.md) | how CatchBench relates to the `auditable` library |

## Citation

<details>
<summary>BibTeX</summary>

If you use CatchBench, please cite the paper:

```bibtex
@misc{zhao2026catchbench,
  title  = {{CatchBench}: When Can an Agent Failure Be Caught?},
  author = {Zhao, Yue and Li, Mengyuan and Li, Ruolin and Wang, Prince Zizhuang and Jiang, Shuli and Pang, Linsey and Xiao, Xiongye and Hu, Xiyang},
  year   = {2026},
  eprint = {2608.22808},
  archivePrefix = {arXiv}
}
```

</details>
