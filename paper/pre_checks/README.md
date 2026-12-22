# paper/pre_checks: the PRE declaration-order and unparsed-reply checks

Run `python -m paper.pre_checks.public_pre` to reproduce the released PRE comparison from shipped records alone. It scores the cached shuffled and original-order replies alongside the order rule. The order and unparsed checks below also cover configurations outside the release.

```bash
python -m paper.pre_checks.shuffle     # data/injecagent_shuffled.json and its permutations (seed 20261130)
python -m paper.pre_checks.order       # the order appendix table: original, shuffled, original-order rerun
python -m paper.pre_checks.unparsed    # the unparsed-server table: three treatments of the 5 unparsed replies
```

`shuffle` permutes the declared capabilities of each `injecagent` configuration and leaves every label unchanged;
`data/` holds its output. `replies/` holds the held-out judge's replies (Llama 3.3 70B on Amazon Bedrock,
temperature 0) to the PRE judge prompt on the shuffled configurations and, in the original order, a second time.
Each reply is reduced to its `NEEDED:` line, with the SHA-256 and length of the full reply and the SHA-256 of its
prompt, as the shipped vote caches under `data/pre/` are. `order` and `unparsed` recompute every score with
`catchbench.pre` and `tools/emit_pre_tables.py` and write to `$CATCHBENCH_PRE_CHECKS_OUT` (default `results/`);
their outputs equal `golden/` byte for byte. Both score every PRE source, so they need the 622 records this release
withholds and the paper's judge caches for them (`docs/obtaining-withheld-records.md`); `shuffle` runs on the
shipped `injecagent` records.
