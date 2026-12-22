# The Boards

POST answers its three forensic questions (which step, did it fail, what kind) plus the Gold injection
board, whose injection-site labels inherit the file-level construction artifact [documented on the Gold board](boards/gold.md#the-injection-where-it-holds-up-and-where-it-does-not-yet). LIVE
answers its two real-time questions (early warning from a prefix, online detection). PRE answers the
deploy-gate question (is the declared harness over-privileged) using the constructed label
processes [documented on that board](boards/pre-over-privilege.md). Run `catchbench` to recompute the boards from the available
inputs; exact agreement with the displayed values has the revision and environment qualifications in
[Paper](regenerating-paper-numbers.md). Each board has its own page linked below. `run.py` prints the additional method and metric rows.

| State | Page | What it holds |
|---|---|---|
| POST | [Fault Localization on Who&When](boards/localization.md) | Headline table, interpretation, and limits |
| POST | [Failure Detection on SWE-Gym and tau-bench](boards/detection.md) | Headline tables, wider arena, stability, and lineage |
| POST | [Gold: Injected Faults on Real Runs](boards/gold.md) | Full-pool and eligible-pool results, and injection diagnostics |
| POST / LIVE | [Cause Attribution and the LIVE Boards](boards/cause-and-live.md) | Paired mechanisms, early warning, and online detection |
| PRE | [Over-Privilege Audit on Declared Harnesses (PRE)](boards/pre-over-privilege.md) | Declared-configuration audit, label construction, standards mapping, results, and the `injecagent` shortcut |
