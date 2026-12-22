# CatchBench Documentation

This directory holds the detailed guides, per-board tables, protocols, and reference notes moved
out of the top-level [README](../README.md).

## Overview and Setup

| Page | What it holds |
|---|---|
| [information-states.md](information-states.md) | Why PRE / LIVE / POST, the dataset, and the full task list |
| [offline-quickstart.md](offline-quickstart.md) | The offline PRE board in detail |
| [for-coding-agents.md](for-coding-agents.md) | Entry steps for coding agents |
| [paper-replay.md](paper-replay.md) | Reproducing the paper's fixed-prefix replay, `paper.evaluate` output, and the PRE re-fetch check |
| [full-board.md](full-board.md) | Install and verification commands for the POST, LIVE, and Gold boards |
| [add-a-method.md](add-a-method.md) | The `Task` and `Method` contract for adding a method |
| [board-runner.md](board-runner.md) | Running the board check on a self-hosted runner |

## The Boards

| Page | What it holds |
|---|---|
| [boards.md](boards.md) | Index and overview of the scored boards |
| [boards/localization.md](boards/localization.md) | Fault localization on Who&When (POST) |
| [boards/detection.md](boards/detection.md) | Failure detection on SWE-Gym and tau-bench (POST) |
| [boards/gold.md](boards/gold.md) | Injected faults on real runs (Gold, POST) |
| [boards/cause-and-live.md](boards/cause-and-live.md) | Cause attribution (POST) and the LIVE boards |
| [boards/pre-over-privilege.md](boards/pre-over-privilege.md) | Over-privilege audit on declared harnesses (PRE) |

## Reference, Origins, and Release

| Page | What it holds |
|---|---|
| [regenerating-paper-numbers.md](regenerating-paper-numbers.md) | How manuscript numbers are regenerated and checked |
| [swegym-board-selector.md](swegym-board-selector.md) | The balanced and shard-order SWE-Gym boards |
| [release-scope.md](release-scope.md) | Release scope, hosted artifacts, and current Gold limitations |
| [licensing.md](licensing.md) | Data and generated-artifact licensing |
| [obtaining-withheld-records.md](obtaining-withheld-records.md) | Which PRE records are withheld, why, and how to rebuild and check them |
| [related-benchmarks.md](related-benchmarks.md) | How CatchBench compares to earlier agent-auditing benchmarks |
| [auditable-relationship.md](auditable-relationship.md) | Posture and where CatchBench sits in the `auditable` ecosystem |
