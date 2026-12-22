# Posture: Branded Name, Neutral Content

Because the benchmark shares a name with one entrant, the relationship is stated explicitly:

- **The borrowed POST labels come from source corpora.** Localization scores against Who&When's
  human-verified attribution; detection scores against SWE-Gym and tau-bench outcome labels. Gold
  injection-site labels and PRE labels are constructed within this benchmark and carry the
  limitations stated on the [Gold](boards/gold.md) and [PRE](boards/pre-over-privilege.md) boards.
- **`auditable` computes most entries, and CatchBench grades them.** The 20 single-step LLM-judge entries replay
  the decisions recorded in this repository's caches through the library's protocol drivers, so the
  board still makes no API call. The data, labels, splits, evaluation protocols, and metrics stay in
  this repository. Before the switch, every library method was compared with its original CatchBench
  implementation sample by sample, by a harness that is public in the `auditable` repository
  (`benchmarks/catchbench_parity`), and the board did not change.
- **The board is checked to read the library.** `tools/board_consumption.py` reruns the board with
  the original scoring code replaced by functions that raise, and again with the library's outputs
  perturbed: the first board completes unchanged, and in the second every migrated entry changes and
  nothing else does.
- **`auditable` is one baseline, not the referee.** Its own methods sit on the board next to a random
  floor, a size-and-counts baseline, PyOD on flattened features, a supervised reference, and a
  full-feature reference. Their scores use the same interface as the other entries, and they are not
  required to lead.


## The Auditable Ecosystem

| Cell | Role | Asset |
|---|---|---|
| Tool | the SDK people build on | [`auditable`](https://github.com/yzhao062/auditable) |
| Evidence | the benchmark methods compete on | **CatchBench** (this repo) |
| Knowledge | the curated reading list | [`awesome-auditable-ai`](https://github.com/yzhao062/awesome-auditable-ai) |
| Method | graph construction and reused loaders | [`GRADE`](https://github.com/yzhao062/grade) |
