# paper/recognition: Who&When recognition at the moment of the mistake

```bash
export GRADE_DIR=/path/to/grade           # GRADE checkout at the pinned commit
python -m paper.recognition.ca_table      # per-judge counts (Table 29 columns, Figure 7)
python -m paper.recognition.differences   # paired differences with the second-step rule (Table 29)
```

Both read the cached step-by-step and all-at-once replies of the eleven judges in `data/llm_judge` and make no model
call. A judge recognizes the decisive step when its first alert falls at the prefix ending in that step and names
it. The released logs keep only each reply's step header, so the final reply's text is not there to tell a run with
no alert from an unclear one; the recognition counts, both Top-1 columns, and every interval of Table 29 are
unaffected and equal `golden/`. Both write to `$CATCHBENCH_RECOGNITION_OUT` (default `results/`). A GRADE
checkout without the cached Who&When traces fetches them once, which needs the `dev-seed` extra, as for `run.py`.
