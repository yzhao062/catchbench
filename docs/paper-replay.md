# Reproduce the Paper

The paper scores its LIVE readers at fixed prefixes: the first k = 4, 6, 8, 12, 16, 24, or 32 steps of
a SWE-Gym or tau-bench run, on one set of five folds. Those results replay from the saved judge answers
in `paper/data/` with numpy alone, without a model call, a download, or a GRADE checkout. From a clone
of this repository:

```bash
python -m pip install numpy
python -m paper.replay --check     # about a minute; ends with "all eight files identical"
```

The command regenerates the eight result files behind the paper's fixed-prefix judge results, request-only
and end-removed controls, repository-reader and request-classifier comparisons, and first alerts with their
finished-trace reference. It
compares each file byte for byte with `paper/golden/`, the golden files of the paper's protocol
(`tests/golden/board.txt` is the golden output of plain `catchbench`). The six `controls: skipping .../C1` lines it
prints are expected: the frontier judges were not run on that control view.

The fits and readings behind the other results ship beside it, each with a README that names its commands and
pinned inputs: `paper/fit` refits the trained and structural readers whose scores `paper/data` holds,
`paper/published` reruns the readings of R-Judge, AgentRewardBench, and AgentErrorBench, `paper/pre_checks` reruns
the PRE declaration-order and unparsed-reply checks, and `paper/recognition` recomputes the Who&When recognition
counts. Each compares its outputs byte for byte with stored reference files.

`python -m paper.evaluate` with no file prints, from the same code, the frontier judges' readings
behind the paper's LIVE findings (their first alerts are shown further below):

```text
== swegym: within-fold ROC-AUC (95% paired bootstrap interval), runs still active at k
point                    gpt62sol                claudeopus55                 gemini4neon
    4        0.748 [0.696, 0.797]        0.823 [0.778, 0.865]        0.769 [0.719, 0.817]
    6        0.747 [0.695, 0.797]        0.806 [0.759, 0.849]        0.759 [0.707, 0.807]
    8        0.744 [0.689, 0.796]        0.790 [0.739, 0.837]        0.754 [0.700, 0.805]
   12        0.731 [0.672, 0.785]        0.804 [0.755, 0.851]        0.765 [0.711, 0.816]
   16        0.738 [0.681, 0.791]        0.818 [0.769, 0.862]        0.782 [0.731, 0.832]
   24        0.731 [0.664, 0.794]        0.822 [0.765, 0.874]        0.784 [0.724, 0.839]
   32        0.745 [0.667, 0.816]        0.824 [0.756, 0.883]        0.766 [0.692, 0.833]
 post        0.893 [0.858, 0.925]        0.918 [0.887, 0.946]        0.911 [0.879, 0.939]
== taubench: within-fold ROC-AUC (95% paired bootstrap interval), runs still active at k
point                    gpt62sol                claudeopus55                 gemini4neon
    4        0.493 [0.436, 0.548]        0.581 [0.523, 0.640]        0.526 [0.462, 0.591]
    6        0.566 [0.509, 0.622]        0.581 [0.523, 0.640]        0.527 [0.470, 0.586]
    8        0.568 [0.511, 0.624]        0.610 [0.552, 0.669]        0.546 [0.486, 0.606]
   12        0.592 [0.534, 0.649]        0.613 [0.554, 0.671]        0.579 [0.524, 0.635]
   16        0.608 [0.548, 0.664]        0.650 [0.594, 0.706]        0.594 [0.536, 0.650]
   24        0.675 [0.612, 0.734]        0.711 [0.649, 0.769]        0.700 [0.641, 0.758]
   32        0.688 [0.608, 0.767]        0.750 [0.669, 0.823]        0.668 [0.578, 0.756]
 post        0.698 [0.642, 0.751]        0.755 [0.697, 0.812]        0.699 [0.641, 0.755]
```

To score a new auditor on exactly the requests the paper's judges read, write a Python file that
defines `score(messages) -> float`, where a higher score means the run is more likely to fail.
`paper/examples/length_auditor.py`, which scores a request by its length, is a model-free example:

```bash
python -m pip install -c .github/ci-constraints.txt -e ".[views]"
python paper/score_auditor.py paper/examples/length_auditor.py --out length.json.gz
python -m paper.evaluate length.json.gz --name length
```

`score_auditor` fetches the board runs and four tokenizers from Hugging Face at pinned revisions (about
400 MB on the first run), renders all 13,133 judge requests, and calls `score` once on each; with the
files cached, the length example takes about half a minute. The requests include three control views
(fields masked, request only, and end removed) beside the growing prefixes. Every rendered request reproduces the SHA-256 stored for the
paper's judges (`python -m paper.views.check_hashes paper/data/request_hashes.json.gz`).
`paper.evaluate` then passes the scores through the paper's own evaluator beside the three frontier
judges: within-fold ROC-AUC at each prefix and on the whole trace, with paired bootstrap intervals, and
the first alert at a 5% false-alarm budget set on passed training runs. It prints the same six
`skipping .../C1` lines as the replay, and `--json OUT` also writes the control, within-repository, and
survivor-matched results. Its first-alert lines for the length example read:

```text
== swegym: first alert at a 5% false-alarm budget on passed training runs
length: failed runs alerted 16/188 (0.085); held-out passed runs alerted 12/188 (0.064)
gpt62sol: failed runs alerted 36/188 (0.191); held-out passed runs alerted 9/188 (0.048)
claudeopus55: failed runs alerted 54/188 (0.287); held-out passed runs alerted 8/188 (0.043)
gemini4neon: failed runs alerted 49/188 (0.261); held-out passed runs alerted 9/188 (0.048)
== taubench: first alert at a 5% false-alarm budget on passed training runs
length: failed runs alerted 16/363 (0.044); held-out passed runs alerted 16/297 (0.054)
gpt62sol: failed runs alerted 40/363 (0.110); held-out passed runs alerted 14/297 (0.047)
claudeopus55: failed runs alerted 51/363 (0.140); held-out passed runs alerted 12/297 (0.040)
gemini4neon: failed runs alerted 65/363 (0.179); held-out passed runs alerted 14/297 (0.047)
```

The released PRE records omit the upstream task and role text. `python tools/pre_refetch_verify.py`
(install the `tools` extra first) re-fetches that text from the source each record names, rebuilds the
held-out judge's prompts, and compares their SHA-256 with the stored hashes. By default it checks the four
sources the release ships; `tools/refetch_verify_results.json` holds the results of the last full run for
the records the release ships.

Plain `catchbench` (see [The Full Board](full-board.md)) prints the method boards. Its LIVE board cuts each run
at fractions of its final length, which no auditor knows while the run is live, so the paper treats
those cells as a retrospective control. The boards also use their own five seeds of folds rather than
the paper's fixed folds.
