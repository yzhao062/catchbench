# Cause Attribution and the LIVE Boards

Three more boards complete the POST and LIVE pillars; `run.py` prints their full tables.

**Cause attribution (POST, what kind).** Given a faulty run, is it stale-state or dropped-grounding?
The substrate is paired, with the same run injected both ways, so run identity and eligibility are
held fixed. The label records which injection was applied; it does not show that these two categories
cover naturally occurring causes. On 166 paired runs the two injections leave opposite traces: a
stale read lengthens the max dependency span (ROC-AUC 0.675, and
0.671 +/- 0.005 across seeds), dropped grounding removes an edge (edge-count 0.566), against a 0.498
floor. Each feature is keyed to one mechanism, so this measures discrimination within the injection
design, not general cause attribution.

**LIVE streaming early warning (can you tell early).** Can a method separate failing from resolved
runs from a growing prefix? This board cuts each run at fractions of its final length, the paper's
retrospective control; the fixed-prefix results are under [Reproduce the Paper](../paper-replay.md).
On SWE-Gym at the 25% prefix the dependency-structure block scores 0.65,
above the flat size-and-counts baseline's 0.52. Random is a label-independent
reference. The raw per-run span point estimate is 0.49 at 25% and is length-confounded.

<img src="../../assets/board_live_prefix.png" alt="Failure ROC-AUC against observed trace prefix on SWE-Gym and tau-bench for six LIVE entrants, with a dashed line at the 0.70 warning bar." width="620">

The dashed line is the 0.70 warning bar, and each curve is one entrant's board ROC-AUC at the four
prefixes. The panels carry point estimates.
Random retains its x reference marker. The panels show a
descriptive domain split, and no comparison across the two corpora is computed. At the shortest
prefix the online per-run span is the lowest nonrandom curve on both corpora and sits just above the
random reference; it is the only setting that is genuinely
online. Drawn by `figure-src/board_live_prefix.py` from `tests/golden/board.txt`.

**LIVE online stale-state detection (catch it live).** The same Gold stale-state injection is detected
online at a fixed false-positive rate instead of localized post-hoc. At realized false-positive rates
of 6.1% and 11.0%, the prefix-only span z-score displays true-positive rates of 0.061 and 0.110; raw
span displays 0.122 and 0.159. Across five injection seeds, the corresponding means are 0.054 and
0.124 for the z-score and 0.098 and 0.151 for raw span. At the displayed 5% target, the dependency-
count control and z-score each display 0.061, while raw span displays 0.122. These cells are point
estimates. They support no claim about the effect of
per-run normalization. These are displayed cells from 82 paired runs. The same clean runs calibrate
and report each empirical threshold, and the five injection seeds reuse those runs rather than
supplying 410 independent observations. The Gold 0.703 value
scores post-hoc within-run localization, a different decision, so it is context rather than a
cross-state effect estimate.
