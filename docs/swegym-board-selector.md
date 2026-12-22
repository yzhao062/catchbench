# SWE-Gym Board Selector

The benchmark runner selects its SWE-Gym runs through `catchbench.swegym_board.load_swegym_runs`,
by its `board` argument or the `CATCHBENCH_SWEGYM_BOARD` environment variable (without modifying the
pinned GRADE checkout); the paper replay and view renderer use the runs recorded in their fold files:

- **`"balanced"` (default):** keeps the same scaffold run and the same resolved runs first, then
  samples unresolved runs per repository (seeded deterministically) to match each repository's
  resolved count, and verifies the ordered keys against the frozen key list shipped in
  `data/firstk/swegym_balanced_keys.json`. The golden board and the first-k records score this board.
- **`"shard-order"`:** reproduces GRADE's `agent_graph_swegym.load_runs()` selection in exact order,
  the SWE-Gym board of earlier releases.

Because both boards share the same class-label vector, fold files (`catchbench.fold_injection`,
`catchbench.firstk`) and saved score files (`unsup_swegym.npz`, `pygod_seed_swegym.npz`) support a
`board_identity` digest of the ordered SWE-Gym run keys. Any file that records an identity must
match the active board; files without one are accepted only on `"shard-order"` (preserving
compatibility with earlier release artifacts) and refused on `"balanced"`.
