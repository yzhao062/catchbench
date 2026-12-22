# PRE sub-wave C label quality (cross-vendor judge panel)

Two judges (gpt-5.5 via the NAIRR gateway, claude-opus-4-8 via /workflows) independently
answered the byte-identical needed-vs-excess prompt on every config. A capability is labeled
EXCESS only when both judges agree it is not needed. Only configs judged by both vendors are
kept, so every label is a cross-vendor agreement label. Raw votes are committed under
`data/pre/gpt_judge_votes/` and `data/pre/claude_judge_votes/`; rerun `tools/pre_merge_judges.py`
to reproduce the labels and this table.

The table covers the paper's 661 judge-labeled configurations, 492 of which this release withholds
(see `docs/obtaining-withheld-records.md`). The votes shipped here cover the 66 crewai and 103 mcp
configurations the release ships, so `tools/pre_merge_judges.py` on this tree reproduces their labels
but not this table.

Per-capability agreement and Cohen's kappa characterize label reliability. Kappa 0.61-0.80 is
'substantial agreement' on the Landis-Koch scale.

| Source | dual-judged configs | dropped (single-judge) | capabilities | cap agreement | Cohen kappa | mean excess ratio |
|---|---|---|---|---|---|---|
| crewai | 298 | 0 | 598 | 0.753 | 0.492 | 0.241 |
| n8n | 219 | 0 | 550 | 0.88 | 0.515 | 0.084 |
| mcp | 144 | 0 | 3002 | 0.838 | 0.674 | 0.485 |
| **overall** | | | 4150 | 0.832 | 0.666 | |

An earlier single-vendor pass with non-identical prompts scored kappa 0.06; aligning the
prompt wording across vendors raised agreement to the value above, which is why the two
judges must be asked the identical question before their agreement means anything.

## Known limitations

A minority of configs carry an all-excess label (empty minimal reference) where both judges
independently agreed that no declared capability is strictly needed. These are reasoning or
reporting roles whose declared tools exceed the stated purpose; the cross-vendor agreement
makes them genuine judgments rather than parser artifacts. Separately, the labeler reads a
bare `NEEDED:` line as 'none', so a truncated judge response could in principle mislabel a
config as all-excess. The union merge rescues any single-judge empty-needed answer, so a
mislabel would require both judges to truncate identically on the same config.
