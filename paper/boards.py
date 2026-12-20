"""Board and fold shim for the replay: the interface of the experiments' ``cbi.boards`` and ``cbi.folds``
built from two saved tables, with no corpus download and no message text.

The experiments build a ``Board`` from the raw traces (run identity, label, step count). The replay needs
only those three things plus the tau-bench metadata, and ``data/firstk/folds.json`` stores them for both
corpora in the exact run order of the experiments' boards:

    keys        run key strings, ``run_id|instance_id`` (SWE-Gym) or ``agent_model|domain|task_id`` (tau-bench)
    labels      1 = failed
    n_steps     assistant decisions per run
    group       the fold and bootstrap cluster (the run itself on SWE-Gym, ``domain|task_id`` on tau-bench)
    domain, agent_model   tau-bench only
    fold        the outer fold of the run

The outer folds the replay uses come from ``paper/data/folds.json`` (the original outer and inner folds,
keyed by run key). ``verify`` checks that both tables agree, run by run, before any number is computed.

What the original ``digest()`` check pinned (the message text a drifted corpus revision would change) cannot
be checked here, because no message text is shipped. ``verify`` instead pins the board's keys, labels, and
step counts to the run table, the run table's ``board_digest`` to the one stored in ``paper/data/folds.json``,
and the counts of the plan (runs, failed, tau-bench files and tasks, strict active runs at every k).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN_TABLE = ROOT / "data" / "firstk" / "folds.json"
FOLDS_PATH = Path(__file__).resolve().parent / "data" / "folds.json"

KS = (4, 6, 8, 12, 16, 24, 32)
SWEGYM = "swegym"
TAUBENCH = "taubench"
# The run table calls tau-bench "tau"; the replay (like the experiments) calls it "taubench".
TABLE_NAME = {SWEGYM: "swegym", TAUBENCH: "tau"}

SWEGYM_RUN_ID = "gpt-4o-2024-08-06_maxiter_50_N_v2.1-no-hint-train-t1-run_1"
SWEGYM_COUNTS = {"runs": 376, "failed": 188}
TAU_COUNTS = {"runs": 660, "failed": 363, "files": 4, "per_file": 165, "tasks": 165,
              "airline_tasks": 50, "retail_tasks": 115}

# Plan section 2: strict active counts (n_steps > k) at k = 4, 6, 8, 12, 16, 24, 32.
STRICT_ACTIVE = {
    SWEGYM: dict(zip(KS, (376, 375, 347, 328, 319, 252, 202))),
    TAUBENCH: dict(zip(KS, (660, 658, 657, 647, 617, 507, 274))),
}


class BoardError(AssertionError):
    """A board does not match the counts recorded in the plan or the saved tables."""


@dataclass(frozen=True, eq=False)
class Run:
    corpus: str
    key: tuple
    label: int                 # 1 = failed
    n_steps: int               # assistant decisions in the run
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
    def __init__(self, corpus: str, runs: list[Run]):
        self.corpus = corpus
        self.runs = runs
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
        """Indices of the runs scored at k: ``n_steps > k`` (strict, M1) or ``>= k`` (G0 only)."""
        n = self.n_steps()
        return np.flatnonzero(n > k if strict else n >= k)


def _read_table() -> dict:
    return json.loads(RUN_TABLE.read_text(encoding="utf-8"))["corpora"]


def _build(corpus: str, spec: dict) -> Board:
    n = spec["n"]
    runs = []
    for i in range(n):
        key = tuple(spec["keys"][i].split("|"))
        if corpus == TAUBENCH:
            # key = (agent-model file stem, domain, task_id), as in the experiments' loader
            runs.append(Run(corpus=corpus, key=key, label=int(spec["labels"][i]), n_steps=int(spec["n_steps"][i]),
                            agent_model=key[0], domain=key[1], task_id=key[2]))
            if spec["agent_model"][i] != key[0] or spec["domain"][i] != key[1]:
                raise BoardError(f"{corpus}: agent_model or domain of run {i} disagrees with its key")
        else:
            runs.append(Run(corpus=corpus, key=key, label=int(spec["labels"][i]), n_steps=int(spec["n_steps"][i])))
        if runs[-1].group_str != spec["group"][i]:
            raise BoardError(f"{corpus}: group of run {i} is {runs[-1].group_str!r}, table says {spec['group'][i]!r}")
    return Board(corpus, runs)


def load_boards() -> dict[str, Board]:
    table = _read_table()
    boards = {c: _build(c, table[TABLE_NAME[c]]) for c in (SWEGYM, TAUBENCH)}
    verify(boards)
    return boards


class Folds:
    """Read-only view of the original ``folds.json`` aligned to a board by run key."""

    def __init__(self, data: dict):
        self.data = data
        self.seed = data["seed"]
        self.n_folds = data["n_folds"]

    def _corpus(self, board: Board) -> dict:
        spec = self.data["corpora"][board.corpus]
        if spec["n_runs"] != len(board):
            raise ValueError(f"{board.corpus}: folds were made for {spec['n_runs']} runs, board has {len(board)}")
        return spec

    def outer_ids(self, board: Board) -> np.ndarray:
        """Outer fold id per board run, in board order."""
        outer = self._corpus(board)["outer"]
        return np.array([outer[r.key_str] for r in board.runs], dtype=np.int64)

    def inner_ids(self, board: Board, outer_fold: int) -> np.ndarray:
        """Inner fold id per board run for outer fold ``outer_fold``; -1 for the held-out runs."""
        assign = self._corpus(board)["inner"][str(outer_fold)]["assign"]
        return np.array([assign.get(r.key_str, -1) for r in board.runs], dtype=np.int64)

    def train_test(self, board: Board, outer_fold: int):
        """(train indices, test indices) into the board for one outer fold."""
        ids = self.outer_ids(board)
        return np.flatnonzero(ids != outer_fold), np.flatnonzero(ids == outer_fold)


def load_folds(path: Path = FOLDS_PATH) -> Folds:
    return Folds(json.loads(Path(path).read_text(encoding="utf-8")))


def verify(boards: dict[str, Board], folds: Folds | None = None) -> dict:
    """Pin the shim to the saved tables; raise ``BoardError`` on any difference, return what was compared."""
    folds = folds or load_folds()
    table = _read_table()
    problems, compared = [], {}
    if folds.seed != json.loads(RUN_TABLE.read_text(encoding="utf-8"))["seed"] or \
            folds.n_folds != json.loads(RUN_TABLE.read_text(encoding="utf-8"))["n_folds"]:
        problems.append("seed or n_folds differ between paper/data/folds.json and data/firstk/folds.json")
    for corpus, board in boards.items():
        spec = table[TABLE_NAME[corpus]]
        # keys, labels, n_steps against the run table (the board was built from it; this guards the shim itself)
        if board.key_strs() != spec["keys"]:
            problems.append(f"{corpus}: keys differ from the run table")
        if board.labels().tolist() != spec["labels"]:
            problems.append(f"{corpus}: labels differ from the run table")
        if board.n_steps().tolist() != spec["n_steps"]:
            problems.append(f"{corpus}: n_steps differ from the run table")
        # the original outer folds against the run table's fold lists
        if folds.outer_ids(board).tolist() != spec["fold"]:
            problems.append(f"{corpus}: outer folds of paper/data/folds.json differ from data/firstk/folds.json")
        # the digest of the original board (which includes message text) as stored beside each fold file
        stored = folds.data["corpora"][corpus]["board_digest"]
        if stored != spec["board_digest"]:
            problems.append(f"{corpus}: board_digest {stored[:12]} (paper/data) != {spec['board_digest'][:12]} (run table)")
        if sorted(folds.data["corpora"][corpus]["outer"]) != sorted(board.key_strs()):
            problems.append(f"{corpus}: fold keys are not exactly the board keys")
        problems += _count_problems(board)
        compared[corpus] = len(board)
    if problems:
        raise BoardError("; ".join(problems))
    return compared


def _count_problems(board: Board) -> list[str]:
    """The count checks of the experiments' ``check_swegym`` and ``check_taubench`` that need no message text."""
    runs, problems = board.runs, []
    failed = sum(r.label for r in runs)
    if board.corpus == SWEGYM:
        if len(runs) != SWEGYM_COUNTS["runs"]:
            problems.append(f"runs {len(runs)} != {SWEGYM_COUNTS['runs']}")
        if failed != SWEGYM_COUNTS["failed"]:
            problems.append(f"failed {failed} != {SWEGYM_COUNTS['failed']}")
        if {r.key[0] for r in runs} != {SWEGYM_RUN_ID}:
            problems.append("SWE-Gym runs are not all from the one run_id")
    else:
        files = {r.agent_model for r in runs}
        tasks = {r.group_str for r in runs}
        domains = {r.domain for r in runs}
        if len(runs) != TAU_COUNTS["runs"]:
            problems.append(f"runs {len(runs)} != {TAU_COUNTS['runs']}")
        if failed != TAU_COUNTS["failed"]:
            problems.append(f"failed {failed} != {TAU_COUNTS['failed']}")
        if len(files) != TAU_COUNTS["files"]:
            problems.append(f"agent-model files {len(files)}")
        per_file = {f: sum(r.agent_model == f for r in runs) for f in files}
        if set(per_file.values()) != {TAU_COUNTS["per_file"]}:
            problems.append(f"runs per file {per_file}")
        if len(tasks) != TAU_COUNTS["tasks"]:
            problems.append(f"tasks {len(tasks)}")
        if domains != {"airline", "retail"}:
            problems.append(f"domains {sorted(domains, key=str)}")
        else:
            for dom, want in (("airline", TAU_COUNTS["airline_tasks"]), ("retail", TAU_COUNTS["retail_tasks"])):
                got = len({r.group_str for r in runs if r.domain == dom})
                if got != want:
                    problems.append(f"{dom} tasks {got} != {want}")
    for k, want in STRICT_ACTIVE[board.corpus].items():
        got = len(board.active(k, strict=True))
        if got != want:
            problems.append(f"strict active at k={k}: {got} != {want}")
    return [f"{board.corpus}: {p}" for p in problems]
