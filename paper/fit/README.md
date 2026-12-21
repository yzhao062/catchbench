# paper/fit: refitting the paper's trained and structural readers

These scripts regenerate the reader score files that `paper/data` ships and `python -m paper.replay` reads:

| Stage | Module | Writes | Reader |
|---|---|---|---|
| structural | `paper.fit.structural` | `strict_structural.json` | size curve (R0), size curve + dependencies (R-dep), agent-model reader (R1) |
| pools | `paper.fit.pools` | `swegym_r5_draw.json`, `swegym_r5_inner_folds.json`, `r5_fit_counts.json` | the outside training pools of the text and embedding classifiers |
| texts | `paper.fit.texts` | `r5_texts/`, `r5_texts_index.jsonl` | the fitted texts of the outside pools |
| r2 | `paper.fit.r2` | `r2_scores.jsonl`, `r2_results.json` | error-string count (R2a) and TF-IDF classifier of the visible steps (R2b) |
| r2_c2 | `paper.fit.r2_c2` | `r2_c2_scores.jsonl`, `r2_c2_results.json` | TF-IDF classifier of the request (request classifier) |
| r5 | `paper.fit.r5` | `r5_scores.jsonl` | embedding classifier (Qwen3-Embedding-4B features) |

```bash
mamba create -n catchbench-fit -c conda-forge python=3.12 scipy=1.18.1 libopenblas=0.3.34
mamba activate catchbench-fit
pip install -c .github/ci-constraints.txt numpy==2.2.6 scikit-learn==1.9.1 torch==2.14.0 -e ".[fit]"
export GRADE_DIR=/path/to/grade             # GRADE checkout at the pinned commit, as for run.py
export HF_HUB_OFFLINE=0                     # the stages default to offline; 0 lets them fetch the pinned traces
python -m paper.fit.run --out fit_out       # every stage but r5, then the check
python -m paper.fit.run --out fit_out --embed-manifest M --embed-out V    # with r5
```

`python -m paper.fit.check fit_out` compares the score and result files with `paper/data` byte for byte, and the
pool and text-index files with the SHA-256 of their canonical JSON without the recorded Python and numpy versions
and the local snapshot path (`golden.json`). For a run without embeddings, use
`python -m paper.fit.check fit_out --no-r5`. In the environment above, on an Apple-silicon Mac, every file matches.
The scipy build decides it: conda-forge's scipy links OpenBLAS, and the PyPI wheel links Apple's Accelerate. With
the PyPI wheel, the pools, the texts, and the request classifier's results are unchanged; the other score files
differ, and the ROC-AUCs of the size curves and the embedding classifier move by at most 0.003 at any prefix. The
run takes about three minutes on a laptop once the pinned traces are in the Hugging Face cache.

The board's texts are the fitted texts of the views `paper.views.build` renders (`full` for R2b and R5, `C2` for
the request classifier). The folds are `paper/data/folds.json`. `boards.py`, `folds.py`, `leak.py`, `manifest.py`
and `_grade.py` give the scripts the interface of the experiments' `cbi` package on top of `paper.views`;
`cbi_fit.py` is the shared fitting procedure (source-balanced class weights, C chosen by inner cross-validated log
loss, nearest-smaller-prefix substitution).

## R5 embeddings

The embedding classifier fits on frozen embeddings, which are not shipped (2 GB). The paper's vectors were computed
once on a GPU serving stack. `python -m paper.fit.embed_manifest --r5-texts-dir fit_out/texts --out manifest.jsonl`
writes all 37,846 texts with their keys; embed each with `Qwen/Qwen3-Embedding-4B` at revision
`5cf2132abc99cad020ac570b19d031efec650f2b` (no instruction prefix, end-of-text token appended, at most 32,768
tokens, last-token pooling, L2-normalized) and write one `{"key": ..., "extra": {"embedding": [...]}}` row per
text. With the paper's vectors, `paper.fit.r5` reproduces `paper/data/r5_scores.jsonl` byte for byte; vectors
from another stack differ slightly, and so do the scores.
