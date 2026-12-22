"""The release split's contract: the committed files agree, and pointers stay pointers.

``tools/emit_pre_release_split.py --check`` guards what the data release may hold, and
``tools/pre_attach_withheld.py`` is how a reader rebuilds a withheld record. Both are exercised here on
copies of the committed files, so a regression fails the suite rather than a later manual run.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import emit_pre_release_split as split  # noqa: E402


@pytest.fixture
def release_copy(tmp_path: Path) -> Path:
    """The split-relevant part of the release tree: data/pre and the notice files."""
    root = tmp_path / "repo"
    shutil.copytree(ROOT / "data" / "pre", root / "data" / "pre")
    shutil.copytree(ROOT / "third_party" / "licenses", root / "third_party" / "licenses")
    return root


def _rewrite_withheld(root: Path, change) -> None:
    path = root / "data" / "pre" / "withheld.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    change(entries)
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def test_the_committed_split_is_consistent():
    assert split.check(ROOT) == 0


def test_a_plain_string_in_a_hashed_field_fails_the_check(release_copy: Path):
    def plant(entries):
        entries[0]["declared_capability_sha256"][0] = "send_email"
    _rewrite_withheld(release_copy, plant)
    assert split.check(release_copy) == 1


def test_a_withheld_record_back_in_the_data_fails_the_check(release_copy: Path):
    withheld = json.loads((release_copy / "data" / "pre" / "withheld.json").read_text(encoding="utf-8"))
    entry = withheld[0]
    (release_copy / "data" / "pre" / "restored.json").write_text(
        json.dumps([{"instance_id": entry["instance_id"], "source": entry["source"]}]), encoding="utf-8")
    assert split.check(release_copy) == 1


def _attach(tmp_path: Path, withheld: list[dict], harvested: list[dict]) -> str:
    (tmp_path / "withheld.json").write_text(json.dumps(withheld), encoding="utf-8")
    (tmp_path / "harvested.json").write_text(json.dumps(harvested), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "pre_attach_withheld.py"), str(tmp_path / "harvested.json"),
         "--withheld", str(tmp_path / "withheld.json"), "--only-harvested"],
        capture_output=True, text=True, check=True)
    return done.stdout


def _unlabeled(row: dict, instance_id: str) -> dict:
    harvested = {key: value for key, value in row.items() if key not in ("labels", "minimal_reference")}
    harvested["instance_id"] = instance_id
    harvested["provenance"] = {**row["provenance"], "license": "UNKNOWN"}
    return harvested


def test_a_restricted_crewai_harvest_is_scoped_by_project(tmp_path: Path):
    """A restricted run numbers its rows from 1; that number may be another project's withheld id."""
    rows = json.loads((ROOT / "data" / "pre" / "crewai.json").read_text(encoding="utf-8"))
    first = rows[0]
    other = next(row for row in rows if row["provenance"]["repo"] != first["provenance"]["repo"])
    withheld = [
        {**split.withheld_entry({**first, "instance_id": "crewai-x007"})},
        {**split.withheld_entry({**other, "instance_id": "crewai-x001"})},
    ]
    report = _attach(tmp_path, withheld, [_unlabeled(first, "crewai-x001")])
    assert "match: 1" in report and "missing: 0" in report and "withheld records in scope: 1" in report


def test_a_harvest_whose_ids_are_not_withheld_is_still_scoped(tmp_path: Path):
    rows = json.loads((ROOT / "data" / "pre" / "crewai.json").read_text(encoding="utf-8"))
    withheld = [split.withheld_entry({**rows[0], "instance_id": "crewai-x007"})]
    report = _attach(tmp_path, withheld, [_unlabeled(rows[0], "crewai-x999")])
    assert "match: 1" in report and "withheld records in scope: 1" in report


def test_writing_a_split_from_cut_records_is_refused(release_copy: Path):
    """Writing from records already cut would replace the record of what was withheld."""
    with pytest.raises(split.SplitError, match="already been cut"):
        split.emit(release_copy)


def test_a_label_merge_without_every_source_leaves_the_corpora_unchanged(tmp_path: Path):
    """--write needs each judge-labeled source with its corpus and both vote files, and writes nothing
    otherwise, even when a corpus file without its votes has been put back."""
    root = tmp_path / "repo"
    for part in ("data/pre", "tools", "src"):
        shutil.copytree(ROOT / part, root / part, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(root / "data" / "pre" / "crewai.json", root / "data" / "pre" / "n8n.json")
    before = (root / "data" / "pre" / "crewai.json").read_bytes()
    # A one-row staging file would replace the crewai corpus if the merge wrote before refusing.
    (root / "data" / "pre_staging").mkdir()
    (root / "data" / "pre_staging" / "crewai.json").write_text(
        json.dumps(json.loads(before)[:1]), encoding="utf-8")
    done = subprocess.run([sys.executable, str(root / "tools" / "pre_merge_judges.py"), "--write"],
                          capture_output=True, text=True)
    assert done.returncode != 0 and "n8n" in done.stderr
    assert (root / "data" / "pre" / "crewai.json").read_bytes() == before
