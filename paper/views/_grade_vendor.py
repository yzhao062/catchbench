"""Loader and step functions vendored from GRADE, so the views render without a GRADE checkout.

Source: https://github.com/yzhao062/grade, checkout HEAD fe6e54d57aff6fd66347561bcc82314017c42707
(the checkout the experiments imported; ``experiment/`` was clean at that commit). The function bodies
below are copied verbatim from:

- ``experiment/agent_graph_openhands.py`` (blob 281cbda716f530d7e405df41be13349696dc470d):
  ``_WRITE_EDITOR_CMDS``, ``_parse_tool_call``, ``to_steps``  (SWE-Gym step function; GRADE's
  ``agent_graph_swegym`` imports it as ``to_steps``).
- ``experiment/agent_graph_swegym.py`` (blob 9e27dd8c7555261049f6b302df7e353d5a58f1b2):
  ``REPO``, ``_traj_col``.
- ``experiment/agent_graph_tau_bench.py`` (blob d900132b3caddf46386510bc98c914b4acaf62e8):
  ``REPO``, ``MODELS``, ``_WRITE_PREFIXES``, ``_NON_DB_TOOLS``, ``_is_write``, ``_is_db_read``,
  ``to_steps``, ``load_runs``.

The step functions and the tau-bench loader are code-identical to GRADE commit
3839a57ac165d58a807fce0a3ff38346732ee936, the commit the README's Full Board pins (the only
difference between the two commits in these three files is the ``agent_graph_swegym`` docstring).

Changes against GRADE, all marked ``# vendored change``:

- ``tau_files`` is ``agent_graph_tau_bench._ensure_files`` with the revision taken from
  ``TAU_REVISION`` below (GRADE hard-codes the same hash) and the ``print``/``SystemExit`` fallback
  replaced by an exception.
- The GRADE-only ``from grade import build_graph, characterize`` imports are not needed and are dropped.
- Nothing else is changed: ``to_steps`` for both corpora and ``_parse_tool_call`` are byte-for-byte
  the GRADE bodies.

Pinned Hugging Face revisions (also in ``tests/golden/board.txt``, line "Corpus revisions"):
SWE-Gym ``baf3a4e4bff514d48ddc08a93a2ade5c126212c7``, tau-bench ``382e57d1784b55c5155f4ef394ef48f1c747a287``.
"""
import json

# ---------------------------------------------------------------------------------------------
# pins
# ---------------------------------------------------------------------------------------------
SWEGYM_REVISION = "baf3a4e4bff514d48ddc08a93a2ade5c126212c7"   # vendored change: explicit pin
TAU_REVISION = "382e57d1784b55c5155f4ef394ef48f1c747a287"      # vendored change: explicit pin
SWEGYM_SHARDS = (                                              # vendored change: the sorted "raw" parquet shards of
    "data/train.raw-00000-of-00003.parquet",                   # ``agent_graph_swegym._shards()`` at SWEGYM_REVISION,
    "data/train.raw-00001-of-00003.parquet",                   # written out so no Hub listing call is needed
    "data/train.raw-00002-of-00003.parquet",
)

# ---------------------------------------------------------------------------------------------
# experiment/agent_graph_swegym.py
# ---------------------------------------------------------------------------------------------
SWEGYM_REPO = "SWE-Gym/OpenHands-Sampled-Trajectories"


def _traj_col(names):
    for c in ("messages", "trajectory", "conversations"):
        if c in names:
            return c
    raise KeyError(f"no trajectory column among {names}")


# ---------------------------------------------------------------------------------------------
# experiment/agent_graph_openhands.py
# ---------------------------------------------------------------------------------------------
_WRITE_EDITOR_CMDS = {"create", "str_replace", "insert", "append", "write"}


def _parse_tool_call(tc):
    """Return (name, file, kind) for one OpenHands tool_call; kind in read/write/run."""
    fn = tc.get("function") or {}
    name = fn.get("name")
    raw = fn.get("arguments") or "{}"
    try:
        args = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except (ValueError, TypeError):
        args = {}
    if name in ("str_replace_editor", "str_replace_based_edit_tool", "edit_file"):
        path = args.get("path") or args.get("file")
        cmd = (args.get("command") or "").lower()
        if cmd in _WRITE_EDITOR_CMDS:
            return (name, path, "write")
        return (name, path, "read")  # view / undo_edit / default = read
    if name in ("bash", "execute_bash", "run"):
        return (name, None, "run")
    if name in ("finish", "submit"):
        return (name, None, "write")
    return (name, None, "run")


def swegym_to_steps(traj):
    """Typed steps with OBSERVED per-file dependencies (same model as SWE-agent).

    One decision step per assistant turn, then one tool_call step per tool_call. A file
    event depends_on the prior event on the SAME file, so repeated view/edit cycles form
    an observed multi-hop chain.
    """
    steps, idx, last_on_file = [], 0, {}
    for msg in traj:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue  # system / user / tool messages are observations
        steps.append({"idx": idx, "agent": "agent", "kind": "decision", "deps": []})
        idx += 1
        for tc in (msg.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            name, f, kind = _parse_tool_call(tc)
            deps = [last_on_file[f]] if (f and f in last_on_file) else []
            steps.append({"idx": idx, "agent": "env", "kind": "tool_call", "deps": deps,
                          "cmd": name, "file": f, "kind_fs": kind})
            if f:
                last_on_file[f] = idx
            idx += 1
    return steps


# ---------------------------------------------------------------------------------------------
# experiment/agent_graph_tau_bench.py
# ---------------------------------------------------------------------------------------------
TAU_REPO = "AgentSuite/tau-bench-trajectories"
# a spread across capability, so run-length / shape varies (weak models retry more)
TAU_MODELS = [
    "claude-4.5-sonnet-thinking-on-10k",
    "gpt-4.1",
    "gpt-4o-mini",
    "Kimi-K2-Instruct",
]
# consequential DB mutations vs reads, by tool-name prefix (tau-bench retail + airline)
_WRITE_PREFIXES = ("book_", "cancel_", "modify_", "update_", "return_", "exchange_", "send_")
# tool calls that touch no DB state (local compute, no-op thought, human handoff,
# static reference lookup); they are tool steps but not part of any write's audit surface
_NON_DB_TOOLS = {"calculate", "think", "transfer_to_human_agents", "list_all_airports"}


def _is_write(name):
    return bool(name) and name.startswith(_WRITE_PREFIXES)


def _is_db_read(name):
    return bool(name) and not _is_write(name) and name not in _NON_DB_TOOLS


def tau_files():
    """vendored change: GRADE's ``_ensure_files`` (same four files, same revision), raising on a miss."""
    from huggingface_hub import hf_hub_download
    paths = []
    for m in TAU_MODELS:
        paths.append(hf_hub_download(TAU_REPO, f"{m}.jsonl", repo_type="dataset", revision=TAU_REVISION))
    return paths


def tau_to_steps(messages, model_name):
    """Normalize one tau-bench task run into typed steps with modeled deps.

    Read and write tool events are observed in the trace. For each consequential
    write we attach every prior DB-read tool step as a conservative temporal upper
    bound on the audit surface; tau-bench does not label the exact causal read
    subset a write used. Non-DB utility calls (calculate, think, handoff) are tool
    steps but are not reads and never enter the audit surface.
    """
    steps, pending, reads_so_far, idx = [], [], [], 0
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue  # the policy text: context, not a step
        if role == "user":
            steps.append({"idx": idx, "agent": "user", "kind": "decision", "deps": []})
            idx += 1
        elif role == "assistant":
            steps.append({"idx": idx, "agent": model_name, "kind": "decision", "deps": []})
            idx += 1
            for tc in (m.get("tool_calls") or []):
                name = (tc.get("function") or {}).get("name") or tc.get("name")
                pending.append(name)
        elif role == "tool":
            name = m.get("name")
            if name is None and pending:
                name = pending.pop(0)
            elif name in pending:
                pending.remove(name)
            write = _is_write(name)
            db_read = _is_db_read(name)
            steps.append({"idx": idx, "agent": "env", "kind": "tool_call",
                          "deps": list(reads_so_far) if write else [],
                          "tool": name, "is_write": write, "is_db_read": db_read})
            if db_read:
                reads_so_far.append(idx)
            idx += 1
    return steps


def tau_load_runs(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue
