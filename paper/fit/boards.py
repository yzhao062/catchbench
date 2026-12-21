"""The board runs with the fields the reader fits use (``cbi.boards.Run`` and ``Board`` of the experiments).

``load_boards`` takes the runs, in order, from ``paper.views.boards.load_boards`` (pinned upstream fetch, step-count,
label and digest checks against ``data/firstk/folds.json``). On tau-bench a run key is ``<agent-model file
stem>|<domain>|<task_id>``, which gives the agent model, domain and task the experiments' loader recorded. Only the
repository-balanced SWE-Gym board is available here.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

SWEGYM = "swegym"
TAUBENCH = "taubench"
SWEGYM_SHARD_ORDER = "shard-order"
SWEGYM_BALANCED = "balanced"
SWEGYM_RUN_ID = "gpt-4o-2024-08-06_maxiter_50_N_v2.1-no-hint-train-t1-run_1"


class BoardError(AssertionError):
    """A board does not match the recorded table."""


@dataclass(frozen=True, eq=False)
class Run:
    corpus: str
    key: tuple
    label: int                 # 1 = failed
    n_steps: int               # len(GRADE to_steps(messages))
    messages: list = field(repr=False)
    agent_model: str | None = None   # tau-bench only; metadata, never part of a text view
    domain: str | None = None        # tau-bench only
    task_id: str | None = None       # tau-bench only

    @property
    def key_str(self) -> str:
        return "|".join(self.key)

    @property
    def group_str(self) -> str:
        """The fold and bootstrap cluster: the run itself on SWE-Gym, the task on tau-bench."""
        if self.corpus == TAUBENCH:
            return f"{self.domain}|{self.task_id}"
        return self.key_str


class Board:
    def __init__(self, corpus: str, runs: list[Run], version: str | None = None):
        self.corpus = corpus
        self.runs = runs
        self.version = version
        self._index = {r.key_str: i for i, r in enumerate(runs)}
        if len(self._index) != len(runs):
            raise BoardError(f"{corpus}: duplicate run keys")

    def __len__(self) -> int:
        return len(self.runs)

    def __iter__(self):
        return iter(self.runs)

    def labels(self) -> np.ndarray:
        return np.array([r.label for r in self.runs], dtype=np.int64)

    def n_steps(self) -> np.ndarray:
        return np.array([r.n_steps for r in self.runs], dtype=np.int64)

    def key_strs(self) -> list[str]:
        return [r.key_str for r in self.runs]

    def group_strs(self) -> list[str]:
        return [r.group_str for r in self.runs]

    def agent_models(self) -> np.ndarray:
        return np.array([r.agent_model or "" for r in self.runs], dtype=object)

    def index_of(self, key_str: str) -> int:
        return self._index[key_str]

    def active(self, k: int, strict: bool = True) -> np.ndarray:
        """Indices of the runs scored at k: ``n_steps > k`` (strict) or ``>= k``."""
        n = self.n_steps()
        return np.flatnonzero(n > k if strict else n >= k)

    def digest(self) -> str:
        """SHA-256 over the canonically sorted (key, label, n_steps, message hash) rows."""
        rows = sorted((r.key_str, r.label, r.n_steps,
                       hashlib.sha256(json.dumps(r.messages, sort_keys=True, ensure_ascii=False,
                                                 default=str).encode("utf-8")).hexdigest())
                      for r in self.runs)
        text = "\n".join(f"{k}\t{y}\t{n}\t{h}" for k, y, n, h in rows)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def swegym_version(version: str | None = None) -> str:
    if version not in (None, SWEGYM_BALANCED):
        raise ValueError(f"only the {SWEGYM_BALANCED!r} SWE-Gym board is available here, not {version!r}")
    return SWEGYM_BALANCED


_check_version = swegym_version


def _local_swegym_shards(g) -> list[str]:
    """The SWE-Gym parquet shards of the pinned revision in the Hugging Face cache (the outside pools read them all)."""
    from pathlib import Path

    from huggingface_hub.constants import HF_HUB_CACHE

    repo_dir = "datasets--" + g.swegym.REPO.replace("/", "--")
    snap = Path(HF_HUB_CACHE) / repo_dir / "snapshots" / g.revisions["SWE-Gym"]
    files = sorted(p.relative_to(snap).as_posix() for p in snap.rglob("*.parquet"))
    if not files:
        raise BoardError(f"no cached SWE-Gym shards under {snap}")
    raw = [f for f in files if "raw" in f.lower()]
    return sorted(raw or files)


def _wrap(view_board) -> Board:
    runs = []
    for r in view_board.runs:
        extra = {}
        if view_board.corpus == TAUBENCH:
            extra = {"agent_model": r.key[0], "domain": r.key[1], "task_id": r.key[2]}
        runs.append(Run(r.corpus, r.key, r.label, r.n_steps, r.messages, **extra))
    return Board(view_board.corpus, runs, version=SWEGYM_BALANCED if view_board.corpus == SWEGYM else None)


def load_boards(swegym_version: str | None = None) -> dict[str, Board]:
    from paper.views.boards import load_boards as load_views

    _check_version(swegym_version)
    views = load_views()
    return {SWEGYM: _wrap(views[SWEGYM]), TAUBENCH: _wrap(views[TAUBENCH])}
