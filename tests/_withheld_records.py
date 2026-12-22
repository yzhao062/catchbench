"""Whether the paper's full PRE data is present in ``data/pre``.

The paper's PRE tables score all 1187 configurations; the release board scores the 565 it ships. A test
of the paper's tables needs the other 622 records and the judge caches of the paper's run in
``data/pre``; without them it skips, naming the page that says how to obtain the records, rather than
failing on rows that are absent by design.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRE_SOURCES = ("crewai", "injecagent", "mcp", "n8n", "sweagent", "synthetic")
SKIP_REASON = (
    "needs the 622 PRE records this release withholds and the paper's judge caches for them; "
    "see docs/obtaining-withheld-records.md"
)


def withheld_rows_present(root: Path = ROOT) -> bool:
    """True when every PRE instance id named in RELEASE_SPLIT.json is in a ``data/pre`` corpus."""
    split_path = root / "data" / "pre" / "RELEASE_SPLIT.json"
    if not split_path.is_file():
        return True  # a tree from before the split holds every record
    expected = set(json.loads(split_path.read_text(encoding="utf-8"))["records"])
    present: set[str] = set()
    for source in PRE_SOURCES:
        path = root / "data" / "pre" / f"{source}.json"
        if path.is_file():
            present.update(row["instance_id"] for row in json.loads(path.read_text(encoding="utf-8")))
    return expected <= present
