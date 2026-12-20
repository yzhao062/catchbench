"""CatchBench-side SWE-Gym board selector and stale-file identity guard.

Supports two SWE-Gym board versions without modifying the pinned GRADE checkout:

- ``"balanced"`` (default since 0.2.0): keeps the same ``run_id`` and the same 188 resolved runs in shard order, then
  draws ``random.Random(0).sample`` per repository (in sorted repository name order) from that
  repository's unresolved runs with at least two steps to match its resolved count, and asserts
  the ordered keys equal the frozen list shipped in ``data/firstk/swegym_balanced_keys.json``.
- ``"shard-order"``: reproduces GRADE's ``agent_graph_swegym.load_runs()`` selection (first 188
  resolved and first 188 unresolved runs of the chosen ``run_id`` in shard order), the board of 0.1.x.

Selection can be chosen via an explicit ``board`` argument or the ``CATCHBENCH_SWEGYM_BOARD``
environment variable (defaulting to ``"balanced"``).

Because both boards share the exact same label vector (``[0]*188 + [1]*188``), fold and score
files carry a ``board_identity`` (SHA-256 of the newline-joined ordered ``run_id|instance_id``
keys). Loading checks that any file recording ``board_identity`` matches the active board, and
accepts files without one only on ``"shard-order"`` so 0.1.4 artifacts keep loading.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from catchbench import _paths
from catchbench.corpora import CORPUS_REVISIONS

BOARD_ENV = "CATCHBENCH_SWEGYM_BOARD"
SHARD_ORDER = "shard-order"
BALANCED = "balanced"
BOARDS = (SHARD_ORDER, BALANCED)

SWEGYM_RUN_ID = "gpt-4o-2024-08-06_maxiter_50_N_v2.1-no-hint-train-t1-run_1"
BALANCED_SEED = 0
SHARD_ORDER_IDENTITY = "492b8eb5796cdc3e320d0fd6f930018e6d35e752f00817f444237c3f4792ff78"


def swegym_board_version(board: str | None = None) -> str:
    """Resolve the active SWE-Gym board version from ``board`` or ``CATCHBENCH_SWEGYM_BOARD``."""
    resolved = board if board is not None else (os.environ.get(BOARD_ENV) or BALANCED)
    if resolved not in BOARDS:
        raise ValueError(f"unknown SWE-Gym board {resolved!r}; expected one of {BOARDS}")
    return resolved


def keys_identity(keys: Sequence[str]) -> str:
    """Return the SHA-256 hex digest of the ordered ``run_id|instance_id`` keys."""
    payload = "\n".join(str(key) for key in keys).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def balanced_keys_path() -> Path:
    """Path to the shipped frozen balanced-board key list."""
    return _paths.data_dir("firstk") / "swegym_balanced_keys.json"


def frozen_balanced_keys() -> list[str]:
    """Return the ordered ``run_id|instance_id`` keys of the balanced SWE-Gym board."""
    data = json.loads(balanced_keys_path().read_text(encoding="utf-8"))
    return [str(key) for key in data["keys"]]


def swegym_board_identity(board: str | None = None) -> str:
    """Return the expected board identity SHA-256 for ``board`` (or the active board)."""
    resolved = swegym_board_version(board)
    if resolved == SHARD_ORDER:
        return SHARD_ORDER_IDENTITY
    return keys_identity(frozen_balanced_keys())


def check_board_identity(
    recorded_identity: str | None,
    board: str | None = None,
    *,
    source: str = "file",
) -> str:
    """Verify a recorded ``board_identity`` against the active SWE-Gym board.

    Files that record an identity must match the active board. Files without one are accepted only
    on ``"shard-order"`` (preserving 0.1.4 compatibility) and refused on ``"balanced"``.
    """
    active = swegym_board_version(board)
    expected = swegym_board_identity(active)
    if recorded_identity is not None:
        if str(recorded_identity) != expected:
            raise ValueError(
                f"{source}: board_identity {recorded_identity!r} does not match active "
                f"SWE-Gym board {active!r} ({expected!r})"
            )
        return active
    if active != SHARD_ORDER:
        raise ValueError(
            f"{source}: missing board_identity; files without a board_identity are accepted "
            f"only on the {SHARD_ORDER!r} board, not {active!r}"
        )
    return active


def load_scores_npz(
    path: str | os.PathLike,
    *,
    corpus: str = "swegym",
    board: str | None = None,
) -> dict[str, np.ndarray]:
    """Load an ``.npz`` score archive, enforcing the SWE-Gym stale-file guard when applicable."""
    file_path = Path(path)
    with np.load(file_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    if corpus == "swegym":
        raw = data.get("board_identity")
        if raw is None:
            recorded = None
        else:
            arr = np.asarray(raw)
            if arr.size != 1:
                raise ValueError(f"{file_path}: invalid board_identity array shape {arr.shape}")
            recorded = str(arr.reshape(-1)[0])
        check_board_identity(recorded, board=board, source=str(file_path))
    return data


def load_scores_meta(
    path: str | os.PathLike,
    *,
    corpus: str = "swegym",
    board: str | None = None,
) -> dict[str, Any]:
    """Load a score metadata JSON file, enforcing the SWE-Gym stale-file guard when applicable."""
    file_path = Path(path)
    meta = json.loads(file_path.read_text(encoding="utf-8"))
    if corpus == "swegym":
        check_board_identity(meta.get("board_identity"), board=board, source=str(file_path))
    return meta


def _local_swegym_shards(sw) -> list[str]:
    """Discover the pinned SWE-Gym parquet shards in the local Hugging Face cache."""
    from huggingface_hub.constants import HF_HUB_CACHE

    revision = next(c for c in CORPUS_REVISIONS if c.name == "SWE-Gym").revision
    snap = Path(HF_HUB_CACHE) / ("datasets--" + sw.REPO.replace("/", "--")) / "snapshots" / revision
    files = sorted(p.relative_to(snap).as_posix() for p in snap.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no cached SWE-Gym shards under {snap}")
    raw = [f for f in files if "raw" in f.lower()]
    return sorted(raw or files)


def _swegym_shards(sw) -> list[str]:
    try:
        return sw._shards()
    except Exception:
        return _local_swegym_shards(sw)


def _iter_shard_rows(sw, hf_hub_download, pq, shard: str):
    """Stream SWE-Gym rows (``len(steps) >= 2``) from one shard in row order."""
    path = hf_hub_download(sw.REPO, shard, repo_type="dataset")
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    tcol = sw._traj_col(names)
    cols = [c for c in (tcol, "resolved", "run_id", "instance_id") if c in names]
    for batch in pf.iter_batches(batch_size=64, columns=cols):
        d = batch.to_pydict()
        for i in range(len(d[tcol])):
            traj = d[tcol][i]
            if isinstance(traj, str):
                traj = json.loads(traj)
            steps = sw.to_steps(traj)
            if len(steps) < 2:
                continue
            resolved = int(d["resolved"][i]) if "resolved" in d else 0
            rid = str(d["run_id"][i]) if "run_id" in d else "all"
            iid = str(d["instance_id"][i]) if "instance_id" in d else ""
            yield {
                "resolved": resolved,
                "steps": steps,
                "run_id": rid,
                "instance_id": iid,
            }


def _select_shard_order(sw, hf_hub_download, pq) -> list[dict[str, Any]]:
    by_run: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for shard in _swegym_shards(sw):
        for row in _iter_shard_rows(sw, hf_hub_download, pq, shard):
            slot = by_run.setdefault(row["run_id"], {0: [], 1: []})
            slot[row["resolved"] ^ 1].append(row)
        balanced = sum(min(len(v[0]), len(v[1])) for v in by_run.values())
        if balanced >= sw.N_PER_CLASS:
            break
    best = max(by_run.values(), key=lambda v: min(len(v[0]), len(v[1])))
    k = min(len(best[0]), len(best[1]))
    runs = best[0][:k] + best[1][:k]
    keys = [f"{r['run_id']}|{r['instance_id']}" for r in runs]
    if keys_identity(keys) != SHARD_ORDER_IDENTITY:
        raise RuntimeError(
            "shard-order SWE-Gym selection keys do not match the expected SHARD_ORDER_IDENTITY"
        )
    return runs


def _select_balanced(sw, hf_hub_download, pq) -> list[dict[str, Any]]:
    passes: list[dict[str, Any]] = []
    fails_by_repo: dict[str, list[dict[str, Any]]] = {}
    for shard in _swegym_shards(sw):
        for row in _iter_shard_rows(sw, hf_hub_download, pq, shard):
            if row["run_id"] != SWEGYM_RUN_ID:
                continue
            if row["resolved"]:
                passes.append(row)
            else:
                repo = row["instance_id"].split("__")[0]
                fails_by_repo.setdefault(repo, []).append(row)
    need = Counter(r["instance_id"].split("__")[0] for r in passes)
    rng = random.Random(BALANCED_SEED)
    fails = [r for repo, n in sorted(need.items()) for r in rng.sample(fails_by_repo[repo], n)]
    runs = passes + fails
    keys = [f"{r['run_id']}|{r['instance_id']}" for r in runs]
    frozen = frozen_balanced_keys()
    if keys != frozen:
        raise RuntimeError(
            f"balanced SWE-Gym selection ({len(keys)} runs) does not match frozen key list "
            f"({len(frozen)} runs) in {balanced_keys_path()}"
        )
    return runs


def load_swegym_runs(board: str | None = None) -> list[dict[str, Any]]:
    """Return SWE-Gym runs for ``board`` (``"shard-order"`` or ``"balanced"``).

    Each returned record carries ``"resolved"`` (int 0/1), ``"steps"`` (list of step dicts from
    GRADE's ``agent_graph_swegym.to_steps``), ``"run_id"``, and ``"instance_id"``. Resolved runs
    always precede unresolved runs in exact board order.
    """
    resolved = swegym_board_version(board)
    # Import _reuse first so huggingface_hub.hf_hub_download is bound to the revision-pinning wrapper.
    import catchbench._reuse  # noqa: F401
    import agent_graph_swegym as sw
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if resolved == SHARD_ORDER:
        return _select_shard_order(sw, hf_hub_download, pq)
    return _select_balanced(sw, hf_hub_download, pq)
