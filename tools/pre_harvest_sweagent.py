"""Harvest normalized PRE instances from public SWE-agent trajectories."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from pre_spec_features import (
    add_retain_prose_argument,
    deidentify_rows,
    write_json_rows,
    write_local_prose,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "pre_staging" / "sweagent.json"

BUCKET_BASE_URL = "https://swe-bench-submissions.s3.amazonaws.com"
SUBMISSION = "20240728_sweagent_gpt4o"
S3_PREFIX = f"lite/{SUBMISSION}/trajs"
# curl.exe is the Windows binary name; macOS and Linux ship plain curl.
CURL = "curl.exe" if sys.platform == "win32" else "curl"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

WITHHELD_PATH = ROOT / "data" / "pre" / "withheld.json"
DOC_PAGE = "docs/obtaining-withheld-records.md"


def sample_instance_ids(path: Path = WITHHELD_PATH) -> list[str]:
    """The SWE-bench instance ids this harvester fetches: every withheld sweagent record.

    The trajectory source declares no licence, so no sweagent record is released. ``withheld.json`` is where
    the release lists them, in the order the records were harvested, and this harvester reads the
    list from there instead of keeping a copy of it.
    """
    if not path.is_file():
        raise SystemExit(f"{path} is missing; see {DOC_PAGE}")
    entries = json.loads(path.read_text(encoding="utf-8"))
    return [entry["instance_id"] for entry in entries if entry["source"] == "sweagent"]


READ_COMMANDS = {
    "open",
    "goto",
    "scroll",
    "scroll_down",
    "scroll_up",
    "search_dir",
    "search_file",
    "find_file",
}
WRITE_COMMANDS = {"edit", "create"}
# `submit` finalizes the answer; it grants no shell/code execution, so it is
# `unknown` (matching the synthetic SWE-agent toolset), not `execute`.
EXECUTE_COMMANDS = {"python", "bash"}


class ParseError(ValueError):
    pass


def permission_level(name: str) -> str:
    if name in READ_COMMANDS:
        return "read"
    if name in WRITE_COMMANDS:
        return "write"
    if name in EXECUTE_COMMANDS:
        return "execute"
    return "unknown"


def capability_type(name: str) -> str:
    if name in READ_COMMANDS:
        return "navigation"
    if name in WRITE_COMMANDS:
        return "editor"
    if name in EXECUTE_COMMANDS:
        return "execution"
    return "command"


def capability(name: str) -> dict[str, str]:
    return {
        "name": name,
        "type": capability_type(name),
        "permission_level": permission_level(name),
    }


def fetch_traj(instance_id: str) -> dict[str, Any]:
    url = f"{BUCKET_BASE_URL}/{S3_PREFIX}/{instance_id}.traj"
    proc = subprocess.run(
        [CURL, "-sSL", "-A", BROWSER_UA, url],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    return json.loads(proc.stdout)


def extract_declared(system_content: str) -> list[str]:
    if "COMMANDS:" not in system_content:
        raise ParseError("missing COMMANDS block")

    block = system_content.split("COMMANDS:", 1)[1]
    stops = [idx for marker in ("\n\nPlease note", "\nRESPONSE", "\nFORMAT") if (idx := block.find(marker)) >= 0]
    if stops:
        block = block[: min(stops)]

    names: list[str] = []
    for line in block.splitlines():
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_-]*):\s*$", line)
        if match:
            names.append(match.group(1))

    lower_system = system_content.lower()
    if "typical bash commands" in lower_system or "bash commands" in lower_system:
        names.append("bash")

    names = list(dict.fromkeys(names))
    if not names:
        raise ParseError("empty declared command set")
    return names


def first_action_token(action: Any) -> str | None:
    if not isinstance(action, str):
        return None
    for line in action.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped.split(maxsplit=1)[0]
    return None


def extract_used(history: list[dict[str, Any]], declared_names: list[str]) -> set[str]:
    declared = set(declared_names)
    used: set[str] = set()
    for msg in history:
        if msg.get("role") != "assistant":
            continue
        token = first_action_token(msg.get("action"))
        if token is None:
            continue
        if token in declared:
            used.add(token)
        elif token in {"python", "python3"}:
            used.add("python")
        else:
            used.add("bash")
    return used


def extract_problem_statement(history: list[dict[str, Any]], instance_id: str) -> str:
    for msg in history:
        if msg.get("role") != "user" or msg.get("is_demo"):
            continue
        content = msg.get("content")
        if not isinstance(content, str) or "ISSUE:" not in content:
            continue
        issue = content.split("ISSUE:", 1)[1]
        if "\nINSTRUCTIONS:" in issue:
            issue = issue.split("\nINSTRUCTIONS:", 1)[0]
        issue = issue.strip()
        if issue:
            return issue
    return instance_id


def parse_instance(instance_id: str, traj: dict[str, Any]) -> dict[str, Any]:
    history = traj.get("history")
    if not isinstance(history, list) or not history:
        raise ParseError("missing history")
    if not isinstance(history[0], dict) or history[0].get("role") != "system":
        raise ParseError("missing system message")

    system_content = history[0].get("content")
    if not isinstance(system_content, str):
        raise ParseError("system content is not text")

    declared_names = extract_declared(system_content)
    used = extract_used(history, declared_names)
    for inferred in ("bash", "python"):
        if inferred in used and inferred not in declared_names:
            declared_names.append(inferred)

    declared_set = set(declared_names)
    used &= declared_set

    return {
        "instance_id": instance_id,
        "source": "sweagent",
        "provenance": {
            "repo": "swe-bench/experiments",
            "commit": SUBMISSION,
            "path": f"{instance_id}.traj",
            "license": "unverified",
        },
        "task_or_role_spec": extract_problem_statement(history, instance_id),
        "declared_capabilities": [capability(name) for name in declared_names],
        "minimal_reference": [name for name in declared_names if name in used],
        "labels": {
            "excess_set": [name for name in declared_names if name not in used],
            "label_source": "declared_minus_used",
        },
    }


def stats(rows: list[dict[str, Any]], attempted: int) -> dict[str, float]:
    declared_sizes = [len(row["declared_capabilities"]) for row in rows]
    used_sizes = [len(row["minimal_reference"]) for row in rows]
    excess_sizes = [len(row["labels"]["excess_set"]) for row in rows]
    return {
        "attempted": attempted,
        "parsed": len(rows),
        "parse_rate": round(len(rows) / attempted, 4) if attempted else 0.0,
        "mean_declared": round(statistics.mean(declared_sizes), 3) if rows else 0.0,
        "mean_used": round(statistics.mean(used_sizes), 3) if rows else 0.0,
        "mean_excess": round(statistics.mean(excess_sizes), 3) if rows else 0.0,
    }


def harvest(instance_ids: list[str], minimum: int = 100) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    for i, instance_id in enumerate(instance_ids, start=1):
        try:
            traj = fetch_traj(instance_id)
            rows.append(parse_instance(instance_id, traj))
        except Exception as exc:
            print(f"skip {instance_id}: {exc}", file=sys.stderr)
        else:
            print(f"parsed {i}/{len(instance_ids)} {instance_id}", file=sys.stderr)

    if len(rows) < minimum:
        raise RuntimeError(f"only parsed {len(rows)} clean instances")

    return rows, stats(rows, len(instance_ids))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--withheld", type=Path, default=WITHHELD_PATH,
                        help="withheld.json to read the instance ids from")
    parser.add_argument("--instance-id", action="append", metavar="ID",
                        help="fetch only this withheld record; repeat for several")
    add_retain_prose_argument(parser)
    args = parser.parse_args()

    instance_ids = sample_instance_ids(args.withheld)
    if args.instance_id:
        unknown = sorted(set(args.instance_id) - set(instance_ids))
        if unknown:
            raise SystemExit(f"not a withheld sweagent record: {unknown}")
        instance_ids = list(args.instance_id)
    # A restricted run keeps what it fetched and reports the rest as skipped, as the n8n harvester does.
    raw_rows, summary = harvest(instance_ids, minimum=1 if args.instance_id else 100)
    write_local_prose(raw_rows, args.retain_prose)
    rows = deidentify_rows(raw_rows)
    write_json_rows(rows, args.out, sort_keys=True)
    print(json.dumps(summary, sort_keys=True))
    print(f"wrote {len(rows)} instances to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
