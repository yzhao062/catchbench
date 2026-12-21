# paper/views: the requests the paper's LLM judges read, without GRADE

Score a new auditor on exactly the views the R3 judges received:

```bash
python paper/score_auditor.py paper/examples/length_auditor.py --out length_auditor.json.gz
```

`paper/score_auditor.py` loads the SWE-Gym and tau-bench board runs of `data/firstk/folds.json` from their upstream
sources at the pinned revisions, renders every request (view `full` at k = 4, 6, 8, 12, 16, 24, 32 where
`n_steps > k` and at `post`; controls `C1` at k = 4, 12, 24, `post`; `C2` with k = null; `C3` at `post`), calls your
`score(messages) -> float` once per request, and writes `[corpus, view, k, run_key, parsed, parse_status]` rows as a
gzip JSON list in the format of `paper/data/judges/*.json.gz` (13,133 rows).

Reproduce the acceptance check (every rendered request's `request_sha256` against a stored answer file):

```bash
python -m paper.views.check_hashes paper/data/request_hashes.json.gz   # all 13,133 requests
pytest tests/test_paper_views.py                                       # a sample of runs, every view
```

## Where the data comes from

| Corpus | Hub repository | Revision | Files |
|---|---|---|---|
| SWE-Gym | `SWE-Gym/OpenHands-Sampled-Trajectories` (dataset) | `baf3a4e4bff514d48ddc08a93a2ade5c126212c7` | `data/train.raw-0000{0,1,2}-of-00003.parquet` |
| tau-bench | `AgentSuite/tau-bench-trajectories` (dataset) | `382e57d1784b55c5155f4ef394ef48f1c747a287` | `claude-4.5-sonnet-thinking-on-10k.jsonl`, `gpt-4.1.jsonl`, `gpt-4o-mini.jsonl`, `Kimi-K2-Instruct.jsonl` |

Both revisions are the ones in `tests/golden/board.txt` ("Corpus revisions"). The Hugging Face cache is used when it holds
the revision; the files are downloaded otherwise (about 300 MB for SWE-Gym, 15 MB for tau-bench, and 85 MB of tokenizer files). The runs are the
376 + 660 keys of `data/firstk/folds.json`, in that order. For every run the step count of GRADE's step function must
equal the table's `n_steps` and the label must equal the table's, and the experiments' board digest (message text
included) must equal `board_digest`; `load_boards()` raises otherwise.

## What was vendored

- From GRADE (`_grade_vendor.py`; commit `fe6e54d57aff6fd66347561bcc82314017c42707`, code-identical to the pinned
  `3839a57ac165d58a807fce0a3ff38346732ee936`): `agent_graph_openhands.{_WRITE_EDITOR_CMDS, _parse_tool_call, to_steps}`
  (the SWE-Gym step function), `agent_graph_swegym._traj_col`, and `agent_graph_tau_bench.{_WRITE_PREFIXES,
  _NON_DB_TOOLS, _is_write, _is_db_read, to_steps, load_runs}` with `_ensure_files` reduced to the pinned download.
- From the experiments' `cbi` package (the paper's experiment code; `paper/fit` gives the reader fits its interface
  on top of these modules):
  `cut.py`, `render.py`, `models.py`, `toks.py` (each header lists the few changes) and, in `build.py`, the request loop of
  `scripts/build_manifest.py` and `cbi/manifest.py`'s `canonical_json` / `request_sha256`. The board classes in
  `boards.py` follow `cbi/boards.py` (`Run`, `Board.digest`, the strict-active counts).

## How `request_sha256` is computed

`sha256(canonical_json(messages))` with `canonical_json = json.dumps(obj, sort_keys=True, separators=(",", ":"),
ensure_ascii=False)` on the OpenAI-format chat messages (`cbi/manifest.py::request_sha256`; the runners re-check it
before every send in `runners/cbi_runner/common.py`). The user message is the R3 prompt around the fitted text
(`render.py`: `R3_SYSTEM`, `R3_USER_PREFIX`, `R3_USER_SUFFIX`, prompt version `r3-v0-provisional`).

## Dependencies

Python 3.12. Rendering needs these packages (versions of the verified run in parentheses):

- `pyarrow` (25.0.1) reads the SWE-Gym shards; `huggingface_hub` (1.32.0) fetches the corpora and tokenizers;
- `transformers` (5.17.0) and `tokenizers` (0.23.2) count tokens through the Qwen3.5, gpt-oss and Qwen3-Embedding tokenizers and
  chat templates, through `jinja2`;
- `tiktoken` (0.14.0) rebuilds the Mistral tekken tokenizer from `tekken.json` (the reconstruction the experiments used;
  `runners/checks/official_token_counts.py` found 0 differences against `mistral_common` on every request). The
  `o200k_base` diagnostic counter of the original is dropped: it never bounds a window, so it cannot change a text, and it
  would need a BPE file download.
- `pytest` (the `dev` extra: `pip install -c .github/ci-constraints.txt -e ".[views,dev]"`) for `tests/test_paper_views.py`. No GPU, no model weights, no API key, no GRADE, no torch.

The window of each view is fitted against the token counts of four tokenizers, so the exact tokenizer files matter. Only
the tokenizer files (never weights) are fetched, at these pinned revisions (`tokenizer.json`/`tekken.json` digests below; the cache and a fresh cold-cache download gave the same `tekken.json`):

| Counter | Repository | Revision | `tokenizer.json` / `tekken.json` sha256 |
|---|---|---|---|
| Qwen3.5-27B (chat template, `enable_thinking=False`; also counts C1 fields) | `Qwen/Qwen3.5-27B-FP8` | `97f5941bf617e31c5e237364a8602ce3f03a551a` | `5f9e4d49...81cb42` |
| gpt-oss-120b (chat template, `reasoning_effort="low"`) | `openai/gpt-oss-120b` | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` | `0614fe83...07d3` |
| Mistral-Small-3.2-24B (tekken, rebuilt with tiktoken) | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | `95a6d26c4bfb886c58daf9d3f7332c857cb27b43` | `6e250168...e7d1` |
| Qwen3-Embedding-4B (plain text + end-of-text token) | `Qwen/Qwen3-Embedding-4B` | `5cf2132abc99cad020ac570b19d031efec650f2b` | `83cdf8c3...eb8d` |

The files fetched per repository are listed in `models.py::TOKENIZER_REPOS`; `toks.file_digests(key)` returns the SHA-256 of
each. The window limits are `32768 - allowance` tokens (allowances 8, 1024, 8 for Qwen, gpt-oss, Mistral) and 32768 for
the embedder, with no margin.
