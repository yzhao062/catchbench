# paper/published: trivial readers on three published audit benchmarks

The readings of Section 4.5 and Appendix H:

| Module | Benchmark | Writes |
|---|---|---|
| `rjudge` | R-Judge (all 571 released records) | `rjudge_results.json`, `rjudge_summary.csv` |
| `rjudge_slices` | R-Judge, the 569 records of the original paper, by slice (Table 6) | `rjudge_slices.json`, `tab_rjudge_slices.tex` |
| `arb` | AgentRewardBench, GPT-4o-mini (neither screenshot nor accessibility tree) | `arb_results.json`, `arb_summary.csv` |
| `arb_judges` | AgentRewardBench, all fifteen published judge variants (Table 32) | `arb_15_judges.json`, `tab_arb_15_judges.tex` |
| `aeb` | AgentErrorBench, three localization rules | `aeb_results.json`, `aeb_table.csv` |

```bash
mamba create -n catchbench-published -c conda-forge python=3.12 scipy=1.18.1 libopenblas=0.3.34
mamba activate catchbench-published
pip install -c .github/ci-constraints.txt numpy==2.2.6 scikit-learn==1.9.1 pandas==2.2.3 -e ".[published]"
python -m paper.published.fetch          # pinned upstream inputs into paper/published/upstream (about 4 GB)
for m in rjudge rjudge_slices arb arb_judges aeb; do python -m paper.published.$m; done
python -m paper.published.check          # every output against golden/, byte for byte
```

Pinned inputs: R-Judge at commit `83ce301da3ad50dd8b397e772863f5411c3d3dc2` of `github.com/Lordog/R-Judge`;
agent-reward-bench at commit `05899fcfe52c925978944a23920373b7a9c63740` of `github.com/McGill-NLP/agent-reward-bench`
and its Hugging Face dataset at revision `b6d17e646009d6cb63d5dd7be78807b680693f61`; AgentErrorBench
(`davide221/agenterrorbench`) at revision `ac71bfa93c9743319060debb0d2278e02b00640f`, which `aeb` downloads itself.
Set `CATCHBENCH_UPSTREAM` to read the inputs from elsewhere and `CATCHBENCH_PUBLISHED_OUT` to write the outputs
elsewhere. `golden/` holds the files the paper used; the TeX tables name their generating command in the first line.
In the environment above, on an Apple-silicon Mac, every output equals `golden/` byte for byte. With the PyPI wheel
of scipy, which links Apple's Accelerate in place of OpenBLAS, every table is unchanged, the fitted thresholds
differ in their last digit, and the two tokenizer rows of `rjudge_results.json` move by a few records.
