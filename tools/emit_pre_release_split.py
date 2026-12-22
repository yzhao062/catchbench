"""Split the PRE records into those CatchBench ships and those it withholds as pointers.

The GitHub data release carries the 56 records CatchBench wrote and the third-party records whose
declared licence is open and whose licence file was retrieved. Any other record is not shipped; ``data/pre/withheld.json`` keeps a pointer to its upstream source and enough hashes to
check a person's own re-harvest of it. See ``docs/obtaining-withheld-records.md``.

The rule, applied to one record of ``data/pre/{crewai,injecagent,mcp,n8n,sweagent,synthetic}.json``:

* SHIPPED when the record is CatchBench-authored (``synthetic.json``), or when
  ``provenance.license`` is one of OPEN_LICENSES and its project is not marked UNRESOLVED in
  ``third_party/licenses/MIT-crewai.md``, ``MIT-mcp.md``, or ``CANONICAL-TEXTS.md``. The project is
  matched by the GitHub owner/repo in ``provenance.repo``, case-insensitively.
* WITHHELD otherwise: ``NOASSERTION``, ``BUSL-1.1``, and any declared licence whose pinned file
  could not be retrieved.

Outputs, both in ``data/pre/``:

* ``RELEASE_SPLIT.json``: per instance id, shipped or withheld, its source, and the reason.
* ``withheld.json``: one entry per withheld record, holding only the instance id, source,
  source location (``provenance``), the SHA-256 of the full row, the labels with every capability name replaced by the
  SHA-256 hex digest of the name, and the digest of each declared capability name in declaration
  order. No capability name, spec token, or other upstream-derived string is copied.

Usage:

    python tools/emit_pre_release_split.py            # needs the FULL records; writes both files
    python tools/emit_pre_release_split.py --check    # offline; the shipped files agree with the split

The default mode refuses to run on records that have already been cut, because it would overwrite
the record of what was withheld with a split of what is left.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PRE_DIR = ROOT / "data" / "pre"
LICENSE_DIR = ROOT / "third_party" / "licenses"
SPLIT_PATH = PRE_DIR / "RELEASE_SPLIT.json"
WITHHELD_PATH = PRE_DIR / "withheld.json"
DOC_PAGE = "docs/obtaining-withheld-records.md"

PRE_SOURCES = ("crewai", "injecagent", "mcp", "n8n", "sweagent", "synthetic")
FIRST_PARTY_SOURCE = "synthetic"
OPEN_LICENSES = ("MIT", "Apache-2.0", "GPL-3.0", "AGPL-3.0-only", "CC-BY-4.0")
UNRESOLVED_FILES = ("MIT-crewai.md", "MIT-mcp.md", "CANONICAL-TEXTS.md")
LABEL_KEYS_KEPT = ("label_source", "judges", "merge_rule")
WITHHELD_KEYS = (
    "instance_id", "source", "provenance", "row_sha256", "minimal_reference", "labels",
    "declared_capability_sha256",
)
SCHEMA_VERSION = 1

# Directories the tree scan in --check does not read.
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}

# Files the tree scan in --check allows to name withheld records by id. Each lists the five PRE
# configurations the held-out judge could not parse, by instance id and capability counts, and holds
# nothing taken from those records. The paper's generated tables pin the SHA-256 of these records, so
# they keep the ids exactly as the paper's run wrote them.
ID_RECORDS = (
    "tools/statistical_tests_results.json",
    "data/firstk/blocks/statistical_tests_results.json",
    "paper/pre_checks/golden/pre_source_revision.json",
)


class SplitError(RuntimeError):
    """The split cannot be produced or does not agree with the committed files."""


def name_sha256(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def row_sha256(row: dict[str, Any]) -> str:
    text = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def project_key(repo: str) -> str:
    """The GitHub owner/repo of a ``provenance.repo`` value, lower-cased."""
    text = repo.strip()
    text = re.sub(r"^https?://github\.com/", "", text, flags=re.IGNORECASE)
    return text.removesuffix(".git").rstrip("/").lower()


def unresolved_projects(license_dir: Path = LICENSE_DIR) -> set[str]:
    """Projects whose pinned licence file could not be retrieved, from the three notice files."""
    found: set[str] = set()
    for name in UNRESOLVED_FILES:
        path = license_dir / name
        if not path.is_file():
            raise SplitError(f"{path} is missing, so UNRESOLVED projects cannot be determined")
        text = path.read_text(encoding="utf-8")
        if name == "CANONICAL-TEXTS.md":
            for line in text.splitlines():
                if line.startswith("|") and "UNRESOLVED" in line:
                    match = re.match(r"\| \[([^\]]+)\]", line)
                    if match:
                        found.add(project_key(match.group(1)))
        else:
            for block in re.split(r"^### ", text, flags=re.MULTILINE)[1:]:
                if "UNRESOLVED" in block:
                    found.add(project_key(block.split("\n", 1)[0]))
    return found


def classify(corpus: str, row: dict[str, Any], unresolved: set[str]) -> tuple[str, str]:
    """(``shipped`` | ``withheld``, reason) for one record of the corpus file ``corpus``."""
    if corpus == FIRST_PARTY_SOURCE:
        return "shipped", "CatchBench-authored synthetic record"
    provenance = row["provenance"]
    license_id = provenance["license"]
    if license_id == "NOASSERTION":
        return "withheld", "no licence recorded"
    if license_id not in OPEN_LICENSES:
        return "withheld", f"declared licence {license_id} is not an open licence"
    if project_key(provenance["repo"]) in unresolved:
        return "withheld", (
            f"declared licence {license_id}, but the project's pinned licence file could not be "
            "retrieved (UNRESOLVED in third_party/licenses)"
        )
    return "shipped", f"open licence {license_id}"


def load_corpora(pre_dir: Path = PRE_DIR) -> dict[str, list[dict[str, Any]]]:
    corpora: dict[str, list[dict[str, Any]]] = {}
    for source in PRE_SOURCES:
        path = pre_dir / f"{source}.json"
        if not path.is_file():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise SplitError(f"{path} must hold a list of PRE records")
        corpora[source] = rows
    return corpora


def withheld_entry(row: dict[str, Any]) -> dict[str, Any]:
    labels = row["labels"]
    provenance = row["provenance"]
    return {
        "instance_id": row["instance_id"],
        "source": row["source"],
        "provenance": {key: provenance[key] for key in ("repo", "commit", "path", "license")},
        "row_sha256": row_sha256(row),
        "minimal_reference": [name_sha256(name) for name in row["minimal_reference"]],
        "labels": {
            "excess_set": [name_sha256(name) for name in labels["excess_set"]],
            **{key: labels[key] for key in LABEL_KEYS_KEPT if key in labels},
        },
        "declared_capability_sha256": [
            name_sha256(capability["name"]) for capability in row["declared_capabilities"]
        ],
    }


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


_HEX64 = re.compile(r"[0-9a-f]{64}")


def assert_no_upstream_strings(entry: dict[str, Any], row: dict[str, Any]) -> None:
    """Nothing of the row's capability names or spec tokens may survive in its withheld entry.

    ``instance_id``, ``source``, ``provenance`` and the label bookkeeping (``label_source``,
    ``judges``, ``merge_rule``) are the pointer and fixed vocabulary. Every other string in the entry
    has to be a SHA-256 hex digest, so a name or token cannot be there in any form, and the entry
    must not hold a digest that is not of a name the row declares.
    """
    labels = entry["labels"]
    hashed = (
        list(entry["minimal_reference"]) + list(labels["excess_set"])
        + list(entry["declared_capability_sha256"]) + [entry["row_sha256"]]
    )
    bad = [value for value in hashed if not isinstance(value, str) or not _HEX64.fullmatch(value)]
    if bad:
        raise SplitError(f"{entry['instance_id']}: withheld entry holds a non-digest string")
    declared = set(entry["declared_capability_sha256"])
    stray = (set(entry["minimal_reference"]) | set(labels["excess_set"])) - declared
    if stray:
        raise SplitError(f"{entry['instance_id']}: a label digest is not of a declared capability")
    extra = set(labels) - {"excess_set", *LABEL_KEYS_KEPT}
    if extra or set(entry) != set(WITHHELD_KEYS):
        raise SplitError(f"{entry['instance_id']}: withheld entry has unexpected fields")
    vocabulary = [labels.get(key) for key in ("label_source", "judges", "merge_rule")]
    upstream = {capability["name"] for capability in row["declared_capabilities"]}
    upstream |= set(row.get("spec_tokens", []))
    for values in row.get("spec_token_overrides", {}).values():
        upstream |= set(values)
    if set(_strings(vocabulary)) & upstream:
        raise SplitError(f"{entry['instance_id']}: label vocabulary collides with an upstream string")


def build_split(corpora: dict[str, list[dict[str, Any]]], unresolved: set[str]
                ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: dict[str, dict[str, str]] = {}
    withheld: list[dict[str, Any]] = []
    counts: dict[str, Counter] = {"shipped": Counter(), "withheld": Counter()}
    for corpus, rows in corpora.items():
        for row in rows:
            instance_id = row["instance_id"]
            if instance_id in records:
                raise SplitError(f"duplicate instance id {instance_id!r}")
            status, reason = classify(corpus, row, unresolved)
            records[instance_id] = {
                "status": status, "corpus": corpus, "source": row["source"], "reason": reason,
            }
            counts[status][corpus] += 1
            if status == "withheld":
                entry = withheld_entry(row)
                assert_no_upstream_strings(entry, row)
                withheld.append(entry)
    split = {
        "schema_version": SCHEMA_VERSION,
        "rule": {
            "shipped_when": [
                "the record is CatchBench-authored (corpus synthetic), or",
                "provenance.license is one of open_licenses and the project is not marked "
                "UNRESOLVED in " + ", ".join(f"third_party/licenses/{n}" for n in UNRESOLVED_FILES),
            ],
            "open_licenses": list(OPEN_LICENSES),
            "project_match": "GitHub owner/repo in provenance.repo, case-insensitive",
            "withheld_pointers": "data/pre/withheld.json",
            "how_to_obtain": DOC_PAGE,
        },
        "counts": {
            "shipped": {"total": sum(counts["shipped"].values()), **dict(sorted(counts["shipped"].items()))},
            "withheld": {"total": sum(counts["withheld"].values()), **dict(sorted(counts["withheld"].items()))},
        },
        "records": records,
    }
    return split, withheld


def render(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def emit(root: Path = ROOT) -> int:
    pre_dir = root / "data" / "pre"
    corpora = load_corpora(pre_dir)
    split_path, withheld_path = pre_dir / SPLIT_PATH.name, pre_dir / WITHHELD_PATH.name
    unresolved = unresolved_projects(root / "third_party" / "licenses")
    split, withheld = build_split(corpora, unresolved)

    if split_path.is_file():
        previous = json.loads(split_path.read_text(encoding="utf-8"))["records"]
        missing = sorted(set(previous) - set(split["records"]))
        if missing:
            raise SplitError(
                f"{len(missing)} records of the committed split are not in data/pre (for example "
                f"{missing[0]}): the records have already been cut, and writing now would replace "
                "the split of the full data with a split of what is left"
            )
    split_path.write_text(render(split), encoding="utf-8", newline="\n")
    withheld_path.write_text(render(withheld), encoding="utf-8", newline="\n")
    shipped, held = split["counts"]["shipped"], split["counts"]["withheld"]
    print(f"wrote {split_path} and {withheld_path}")
    print(f"shipped {shipped['total']}: " + ", ".join(f"{k} {v}" for k, v in shipped.items() if k != "total"))
    print(f"withheld {held['total']}: " + ", ".join(f"{k} {v}" for k, v in held.items() if k != "total"))
    return 0


_TOKEN = re.compile(rb"[A-Za-z0-9_-]+")


def _scan_tree(root: Path, ids: set[str], exempt: set[Path]) -> list[tuple[str, str]]:
    """Files under ``root`` that hold a withheld instance id as a whole token.

    A token matches ``[A-Za-z0-9_-]+``, so an id is found in ``"<id>"`` and in
    ``data/<id>.json`` but not inside a longer token such as ``<id>0``. The first hit per file is
    reported.
    """
    if not ids:
        return []
    wanted = {i.encode("utf-8") for i in ids}
    hits: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts) or not path.is_file():
            continue
        if path.resolve() in exempt:
            continue
        found = wanted.intersection(_TOKEN.findall(path.read_bytes()))
        if found:
            hits.append((path.relative_to(root).as_posix(), min(found).decode("utf-8")))
    return hits


def check(root: Path = ROOT) -> int:
    pre_dir = root / "data" / "pre"
    split_path, withheld_path = pre_dir / SPLIT_PATH.name, pre_dir / WITHHELD_PATH.name
    problems: list[str] = []
    for path in (split_path, withheld_path):
        if not path.is_file():
            problems.append(f"{path.relative_to(root).as_posix()} is missing")
    if problems:
        return _fail(problems)

    split = json.loads(split_path.read_text(encoding="utf-8"))
    withheld = json.loads(withheld_path.read_text(encoding="utf-8"))
    records = split["records"]
    shipped_ids = {i for i, r in records.items() if r["status"] == "shipped"}
    withheld_ids = {i for i, r in records.items() if r["status"] == "withheld"}
    if shipped_ids & withheld_ids:
        problems.append("an instance id is both shipped and withheld")

    unresolved = unresolved_projects(root / "third_party" / "licenses")
    corpora = load_corpora(pre_dir)
    present: set[str] = set()
    for corpus, rows in corpora.items():
        for row in rows:
            instance_id = row["instance_id"]
            present.add(instance_id)
            entry = records.get(instance_id)
            if entry is None:
                problems.append(f"{corpus}.json holds {instance_id}, which RELEASE_SPLIT.json does not list")
                continue
            if entry["status"] != "shipped":
                problems.append(f"{corpus}.json holds {instance_id}, which RELEASE_SPLIT.json marks withheld")
                continue
            if entry["corpus"] != corpus or entry["source"] != row["source"]:
                problems.append(f"{instance_id}: RELEASE_SPLIT.json records a different source or corpus")
            if classify(corpus, row, unresolved)[0] != "shipped":
                problems.append(f"{instance_id} does not satisfy the shipping rule")
    for instance_id in sorted(shipped_ids - present):
        problems.append(f"RELEASE_SPLIT.json marks {instance_id} shipped, but no data/pre file holds it")

    counts = Counter()
    for instance_id in shipped_ids:
        counts[("shipped", records[instance_id]["corpus"])] += 1
    for instance_id in withheld_ids:
        counts[("withheld", records[instance_id]["corpus"])] += 1
    for status in ("shipped", "withheld"):
        recorded = {k: v for k, v in split["counts"][status].items() if k != "total"}
        actual = {c: n for (s, c), n in counts.items() if s == status}
        if recorded != dict(sorted(actual.items())) or split["counts"][status]["total"] != sum(actual.values()):
            problems.append(f"RELEASE_SPLIT.json counts for {status} disagree with its records")

    if not isinstance(withheld, list):
        problems.append("withheld.json must hold a list of entries")
    else:
        listed = [e.get("instance_id") for e in withheld]
        if len(set(listed)) != len(listed) or set(listed) != withheld_ids:
            problems.append("withheld.json does not list exactly the withheld instance ids of RELEASE_SPLIT.json")
        for entry in withheld:
            if set(entry) != set(WITHHELD_KEYS):
                problems.append(f"withheld.json entry {entry.get('instance_id')} has keys {list(entry)}")
                continue
            recorded = records.get(entry["instance_id"])
            if recorded and recorded["source"] != entry["source"]:
                problems.append(f"withheld.json entry {entry['instance_id']} has a different source")
            if len(entry["declared_capability_sha256"]) != len(set(entry["declared_capability_sha256"])):
                problems.append(f"withheld.json entry {entry['instance_id']} repeats a capability hash")
            problems.extend(_pointer_problems(entry))

    exempt = {split_path.resolve(), withheld_path.resolve(), *((root / name).resolve() for name in ID_RECORDS)}
    hits = _scan_tree(root, withheld_ids, exempt)
    for relative, instance_id in hits:
        problems.append(f"withheld id {instance_id} appears in {relative}")

    if problems:
        return _fail(problems)
    held, shipped = split["counts"]["withheld"]["total"], split["counts"]["shipped"]["total"]
    print(f"pre release split is consistent: {shipped} shipped, {held} withheld, "
          f"no withheld instance id elsewhere in the tree outside {len(ID_RECORDS)} result records")
    return 0


def _pointer_problems(entry: dict[str, Any]) -> list[str]:
    """Check one committed withheld entry: digest formats, allowed keys, and label membership in its roster.

    Every hashed field must hold SHA-256 hex digests, the labels may carry only the excess digests and
    the fixed bookkeeping keys, ``provenance`` only its four keys, and a label digest must be of a declared
    capability.
    """
    name = entry.get("instance_id")
    labels, provenance = entry.get("labels"), entry.get("provenance")
    if not isinstance(labels, dict) or not isinstance(provenance, dict):
        return [f"withheld.json entry {name} has no labels or provenance object"]
    problems = []
    if set(provenance) != {"repo", "commit", "path", "license"}:
        problems.append(f"withheld.json entry {name} has provenance keys {sorted(provenance)}")
    if set(labels) - {"excess_set", *LABEL_KEYS_KEPT}:
        problems.append(f"withheld.json entry {name} has label keys {sorted(labels)}")
    hashed = [*entry["minimal_reference"], *labels.get("excess_set", []),
              *entry["declared_capability_sha256"], entry["row_sha256"]]
    if any(not isinstance(value, str) or not _HEX64.fullmatch(value) for value in hashed):
        problems.append(f"withheld.json entry {name} holds a non-digest value in a hashed field")
    elif (set(entry["minimal_reference"]) | set(labels.get("excess_set", []))) - set(
            entry["declared_capability_sha256"]):
        problems.append(f"withheld.json entry {name} has a label digest that is not of a declared capability")
    return problems


def _fail(problems: list[str]) -> int:
    print("PRE RELEASE SPLIT DISAGREES WITH THE COMMITTED FILES", file=sys.stderr)
    for problem in problems[:40]:
        print(f"  {problem}", file=sys.stderr)
    if len(problems) > 40:
        print(f"  ... and {len(problems) - 40} more", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="offline: confirm the shipped files and RELEASE_SPLIT.json agree")
    args = parser.parse_args()
    try:
        return check(ROOT) if args.check else emit(ROOT)
    except SplitError as exc:
        print(f"refusing to continue: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
