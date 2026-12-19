"""The SWE-Gym and tau-bench board runs, loaded from the pinned upstream revisions without GRADE.

Selection. ``data/firstk/folds.json`` lists the board runs (``corpora.swegym.keys``, ``corpora.tau.keys``) with
each run's label and ``n_steps``. This module fetches the two corpora at the revisions pinned in
``tests/golden/board.txt``:

- SWE-Gym: ``SWE-Gym/OpenHands-Sampled-Trajectories`` @ ``baf3a4e4bff514d48ddc08a93a2ade5c126212c7``, the three
  ``train.raw`` parquet shards. Key = ``run_id|instance_id``; label = 1 - ``resolved``.
- tau-bench: ``AgentSuite/tau-bench-trajectories`` @ ``382e57d1784b55c5155f4ef394ef48f1c747a287``, the four agent-model
  files GRADE reads. Key = ``<file stem>|<task_name>|<meta.task_id>``; label = 1 - ``eval_result.db_match``.

The module picks exactly the listed runs in the listed order, and checks, per run, that the step count of the GRADE
step function (vendored in ``_grade_vendor``) equals the table's ``n_steps`` and that the label equals the table's.
Rows are filtered the way the experiments' loader (``cbi.boards``) filters: SWE-Gym runs with fewer than two
steps are not board runs; tau-bench runs need at least three messages, an ``eval_result`` with ``db_match``, and
at least two steps.

The Hugging Face cache is used when it holds the pinned revision; the files are fetched otherwise.
``Board.digest`` is the experiments' board digest (``cbi.boards.Board.digest``); ``folds.json`` stores it as
``board_digest`` and ``load_boards`` checks it, so the message text is verified, not only the counts.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import FOLDS_PATH, KS
from . import _grade_vendor as gv

SWEGYM = "swegym"
TAUBENCH = "taubench"
FOLDS_NAME = {SWEGYM: "swegym", TAUBENCH: "tau"}     # corpus names in folds.json

# Strict active counts (n_steps > k) at k = 4, 6, 8, 12, 16, 24, 32 recorded by the experiments.
STRICT_ACTIVE = {
    SWEGYM: dict(zip(KS, (376, 370, 318, 286, 272, 211, 159))),
    TAUBENCH: dict(zip(KS, (660, 658, 657, 647, 617, 507, 274))),
}


class BoardError(AssertionError):
    """A board does not match the table of ``folds.json``."""


@dataclass(frozen=True, eq=False)
class Run:
    corpus: str
    key: tuple
    label: int                 # 1 = failed
    n_steps: int               # len(GRADE to_steps(messages))
    messages: list = field(repr=False)

    @property
    def key_str(self) -> str:
        return "|".join(self.key)


class Board:
    def __init__(self, corpus: str, runs: list[Run]):
        self.corpus = corpus
        self.runs = runs

    def __len__(self) -> int:
        return len(self.runs)

    def __iter__(self):
        return iter(self.runs)

    def active(self, k: int) -> list[int]:
        """Indices of the runs scored at k: ``n_steps > k`` (strict)."""
        return [i for i, r in enumerate(self.runs) if r.n_steps > k]

    def digest(self) -> str:
        """SHA-256 over the canonically sorted (key, label, n_steps, message hash) rows (``cbi.boards.Board.digest``)."""
        rows = sorted((r.key_str, r.label, r.n_steps,
                       hashlib.sha256(json.dumps(r.messages, sort_keys=True, ensure_ascii=False,
                                                 default=str).encode("utf-8")).hexdigest())
                      for r in self.runs)
        text = "\n".join(f"{k}\t{y}\t{n}\t{h}" for k, y, n, h in rows)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _download(repo: str, filename: str, revision: str) -> str:
    from huggingface_hub import hf_hub_download

    try:   # cache first: a commit-hash revision in the cache needs no network call
        return hf_hub_download(repo, filename, repo_type="dataset", revision=revision, local_files_only=True)
    except Exception:
        return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def _split(key: str, parts: int) -> tuple:
    out = tuple(key.split("|", parts - 1))
    if len(out) != parts:
        raise BoardError(f"malformed run key {key!r}")
    return out


def _unique(found: dict, key: tuple, corpus: str) -> None:
    if key in found:
        raise BoardError(f"{corpus}: run {key} occurs twice upstream; the key does not identify one run")


# --------------------------------------------------------------------------------------------
# SWE-Gym
# --------------------------------------------------------------------------------------------

def _fetch_swegym(wanted: set[tuple]) -> dict[tuple, dict]:
    """Stream the pinned shards and keep the wanted (run_id, instance_id) rows with at least two steps."""
    import pyarrow.parquet as pq

    found: dict[tuple, dict] = {}
    for shard in gv.SWEGYM_SHARDS:
        pf = pq.ParquetFile(_download(gv.SWEGYM_REPO, shard, gv.SWEGYM_REVISION))
        names = pf.schema_arrow.names
        tcol = gv._traj_col(names)
        cols = [c for c in (tcol, "resolved", "run_id", "instance_id") if c in names]
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            ids = batch.select(["run_id", "instance_id"]).to_pydict()
            hit = [i for i, (rid, iid) in enumerate(zip(ids["run_id"], ids["instance_id"]))
                   if (rid, str(iid)) in wanted]
            if not hit:
                continue
            d = batch.take(hit).to_pydict()
            for j in range(len(hit)):
                traj = d[tcol][j]
                if isinstance(traj, str):
                    traj = json.loads(traj)
                steps = gv.swegym_to_steps(traj)
                if len(steps) < 2:
                    continue
                key = (d["run_id"][j], str(d["instance_id"][j]))
                _unique(found, key, SWEGYM)
                found[key] = {"label": 1 - int(d["resolved"][j]), "n_steps": len(steps), "messages": traj}
        if len(found) == len(wanted):
            break   # GRADE's load_runs also stops reading shards once it has what it needs
    return found


# --------------------------------------------------------------------------------------------
# tau-bench
# --------------------------------------------------------------------------------------------

def _fetch_tau(wanted: set[tuple]) -> dict[tuple, dict]:
    found: dict[tuple, dict] = {}
    for model in gv.TAU_MODELS:
        path = _download(gv.TAU_REPO, f"{model}.jsonl", gv.TAU_REVISION)
        stem = Path(path).name.removesuffix(".jsonl")
        for rec in gv.tau_load_runs([path]):
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                continue
            er = rec.get("eval_result") or {}
            if "db_match" not in er:
                continue
            steps = gv.tau_to_steps(msgs, rec.get("model_path", "model"))
            if len(steps) < 2:
                continue
            domain = str(rec.get("task_name"))
            task_id = str((rec.get("meta") or {}).get("task_id"))
            key = (stem, domain, task_id)
            if key not in wanted:
                continue
            _unique(found, key, TAUBENCH)
            found[key] = {"label": 0 if bool(er["db_match"]) else 1, "n_steps": len(steps), "messages": msgs}
    return found


# --------------------------------------------------------------------------------------------
# boards
# --------------------------------------------------------------------------------------------

def _build(corpus: str, table: dict) -> Board:
    keys = table["keys"]
    parts = 2 if corpus == SWEGYM else 3
    tuples = [_split(k, parts) for k in keys]
    wanted = set(tuples)
    if len(wanted) != len(keys):
        raise BoardError(f"{corpus}: duplicate keys in folds.json")
    found = (_fetch_swegym if corpus == SWEGYM else _fetch_tau)(wanted)
    missing = [k for k in tuples if k not in found]
    if missing:
        raise BoardError(f"{corpus}: {len(missing)} listed runs not found upstream, first {'|'.join(missing[0])}")
    runs, bad = [], []
    for key, label, n_steps in zip(tuples, table["labels"], table["n_steps"]):
        f = found[key]
        if f["n_steps"] != n_steps or f["label"] != label:
            bad.append((key, f["n_steps"], n_steps, f["label"], label))
        runs.append(Run(corpus, key, f["label"], f["n_steps"], f["messages"]))
    if bad:
        raise BoardError(f"{corpus}: {len(bad)} runs differ from the table in (n_steps, label); first {bad[0]}")
    board = Board(corpus, runs)
    for k, want in STRICT_ACTIVE[corpus].items():
        got = len(board.active(k))
        if got != want:
            raise BoardError(f"{corpus}: strict active at k={k}: {got} != {want}")
    if board.digest() != table["board_digest"]:
        raise BoardError(f"{corpus}: board digest {board.digest()} != folds.json board_digest {table['board_digest']}")
    return board


def load_boards(folds_path: Path | str = FOLDS_PATH, corpora: tuple = (SWEGYM, TAUBENCH)) -> dict[str, Board]:
    """The board runs of ``folds.json``, in its order, as ``{corpus: Board}`` (corpus names ``swegym``, ``taubench``)."""
    folds = json.loads(Path(folds_path).read_text(encoding="utf-8"))["corpora"]
    return {c: _build(c, folds[FOLDS_NAME[c]]) for c in corpora}
