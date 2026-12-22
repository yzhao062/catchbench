"""Check a re-harvested PRE row against ``data/pre/withheld.json`` and attach its hashed labels.

A withheld record is not shipped. ``data/pre/withheld.json`` keeps, per record, the SHA-256 of the
full row, the labels with every capability name replaced by the SHA-256 of the name, and the hash of
each declared capability name in declaration order. A person who re-harvests the record from its
upstream source (see ``docs/obtaining-withheld-records.md``) holds the capability names, so this tool
maps the label hashes back to names, rebuilds the full row, and compares its SHA-256 with
``row_sha256``.

A harvested row is paired with a withheld record first by source location (repo, commit, path) plus the
hashed declared-capability roster, in file order among rows that share both, and only then by
instance id. Pairing by source location matters for ``crewai``, whose harvester numbers rows after
de-duplication, so one upstream project that can no longer be fetched renumbers every row after it;
a crewai row is never paired by id. The paired row takes the withheld record's instance id.

For each paired row the tool

1. hashes the row's declared capability names and requires them to equal ``declared_capability_sha256``
   (same names, same order), because the label hashes are only meaningful against that roster;
2. sets ``minimal_reference`` and ``labels`` from the hashed labels, and sets ``provenance.license`` to
   the declared licence recorded in ``withheld.json`` (a harvester writes its own placeholder there);
3. hashes the rebuilt row exactly as ``tools/emit_pre_release_split.py`` does and compares.

Each row is reported ``match`` (the rebuilt row has the recorded canonical JSON digest, so it is the row
the benchmark scored),
``differs`` (the upstream source has changed, or the harvest ran under different settings), or
``roster`` (a row with that instance id declares different capabilities, so labels cannot be
attached). A withheld record with no row in the harvest is reported ``missing``.

Usage:

    python tools/pre_attach_withheld.py HARVESTED.json [--output ATTACHED.json] [--source n8n]
    python tools/pre_attach_withheld.py HARVESTED.json --only-harvested   # after a restricted harvest

A restricted harvest (``--repo``, ``--server``, ``--template-id``, ``--instance-id``) fetches only some
records, so without ``--only-harvested`` every other withheld record of the source is reported
``missing``. With it, crewai records are selected by repository and revision, and other sources' records
by instance id.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from emit_pre_release_split import WITHHELD_PATH, name_sha256, row_sha256  # noqa: E402


def attach(row: dict[str, Any], entry: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """The rebuilt row (or None) and a status of ``match``, ``differs``, or ``roster``."""
    names = [capability["name"] for capability in row["declared_capabilities"]]
    hashes = [name_sha256(name) for name in names]
    if hashes != entry["declared_capability_sha256"]:
        return None, "roster"
    by_hash = dict(zip(hashes, names))
    rebuilt = json.loads(json.dumps(row))
    rebuilt["provenance"]["license"] = entry["provenance"]["license"]
    rebuilt["minimal_reference"] = [by_hash[h] for h in entry["minimal_reference"]]
    rebuilt["labels"] = {**entry["labels"], "excess_set": [by_hash[h] for h in entry["labels"]["excess_set"]]}
    status = "match" if row_sha256(rebuilt) == entry["row_sha256"] else "differs"
    return rebuilt, status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("harvested", type=Path, help="JSON list written by a tools/pre_harvest_*.py run")
    parser.add_argument("--withheld", type=Path, default=WITHHELD_PATH)
    parser.add_argument("--output", type=Path, help="write the rebuilt rows here (every row that could be attached)")
    parser.add_argument("--source", help="only report withheld records of this source (default: those in the harvest)")
    parser.add_argument("--only-harvested", action="store_true",
                        help="after a restricted harvest, report only the records it targeted")
    args = parser.parse_args()

    if not args.withheld.is_file():
        print(f"{args.withheld} is missing", file=sys.stderr)
        return 2
    withheld = {entry["instance_id"]: entry for entry in json.loads(args.withheld.read_text(encoding="utf-8"))}
    harvested = {row["instance_id"]: row for row in json.loads(args.harvested.read_text(encoding="utf-8"))}

    # The harvested rows name their own source; a restricted crewai run numbers its rows from 1, so
    # their ids need not be withheld ids at all.
    sources = {args.source} if args.source else {row["source"] for row in harvested.values()}
    wanted = [i for i, e in withheld.items() if e["source"] in sources]
    if args.only_harvested:
        # crewai rows are numbered after de-duplication, so a restricted harvest numbers them from 1 and
        # their project (repo and commit) is what identifies them. n8n, sweagent, and mcp rows keep a
        # stable id (an mcp id carries the server's place in the source list, and --server keeps it),
        # and every sweagent row shares one repo and commit, so for those the id is the key.
        # A crewai id in the harvest says nothing, since a restricted run numbers from 1 and its first
        # row can carry another project's withheld id; a crewai record is in scope only by project.
        harvested_projects = {(r["provenance"]["repo"], r["provenance"]["commit"]) for r in harvested.values()}
        wanted = [
            i for i in wanted
            if (withheld[i]["source"] != "crewai" and i in harvested)
            or (withheld[i]["source"] == "crewai"
                and (withheld[i]["provenance"]["repo"], withheld[i]["provenance"]["commit"]) in harvested_projects)
        ]

    def pointer(provenance: dict[str, Any], hashes: list[str]) -> tuple:
        return (provenance["repo"], provenance["commit"], provenance["path"], tuple(hashes))

    pool: dict[tuple, list[str]] = {}
    for instance_id, row in harvested.items():
        names = [capability["name"] for capability in row["declared_capabilities"]]
        key = pointer(row["provenance"], [name_sha256(name) for name in names])
        pool.setdefault(key, []).append(instance_id)

    results: dict[str, str] = {}
    renumbered = 0
    rebuilt_rows: dict[str, dict[str, Any]] = {}
    used: set[str] = set()
    for instance_id in wanted:
        entry = withheld[instance_id]
        key = pointer(entry["provenance"], entry["declared_capability_sha256"])
        candidates = [i for i in pool.get(key, []) if i not in used]
        if not candidates:
            continue
        source_id = candidates[0]
        used.add(source_id)
        row = {**harvested[source_id], "instance_id": instance_id}
        renumbered += source_id != instance_id
        rebuilt, results[instance_id] = attach(row, entry)
        rebuilt_rows[instance_id] = rebuilt
    for instance_id in wanted:
        if instance_id in results:
            continue
        row = harvested.get(instance_id)
        # A crewai id says nothing about the row that carries it, because the harvester numbers rows
        # after de-duplication and a project it cannot fetch shifts every number after it.
        if row is None or instance_id in used or withheld[instance_id]["source"] == "crewai":
            results[instance_id] = "missing"
            continue
        used.add(instance_id)
        rebuilt, results[instance_id] = attach(row, withheld[instance_id])
        if rebuilt is not None:
            rebuilt_rows[instance_id] = rebuilt

    counts = Counter(results.values())
    for status in ("match", "differs", "roster", "missing"):
        print(f"{status}: {counts.get(status, 0)}")
    print(f"withheld records in scope: {len(wanted)}; paired under a different instance id: {renumbered}; "
          f"harvested rows not paired with a withheld record: {len(harvested) - len(used)}")
    for instance_id, status in results.items():
        if status != "match":
            print(f"  {status} {instance_id}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rows = [rebuilt_rows[i] for i in wanted if i in rebuilt_rows]
        args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {len(rows)} rebuilt rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
