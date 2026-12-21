"""Release sanitization contracts: no retained upstream prose, no workstation paths, current NOTICE."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_AAO_LINE = re.compile(r"^(?:MISTAKE_STEP:\s*\d+|RANKING:\s*(?:\d+(?:,\s*\d+)*)?)$")
_SBS_LINE = re.compile(r"^\[0\.\.\d+\] $")
_BS_LINE = re.compile(r"^\[\d+-\d+ mid\d+\] (?:FIRST|SECOND) :: $")
_NEEDED_LINE = re.compile(r"^NEEDED:(?: .*)?$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PRIVATE_PATH_RE = re.compile(
    r"C:[\\/]+Users|/Users/|/home/[A-Za-z]",
    re.IGNORECASE,
)


def test_whoandwhen_caches_carry_only_parsed_headers_and_digests():
    files = sorted((ROOT / "data" / "llm_judge").glob("whoandwhen__*.json")) + sorted(
        p for p in (ROOT / "data" / "llm_judge_addendum").glob("whoandwhen__all_at_once__*.json")
        if not p.name.endswith(".sidecar.json")
    )
    assert len(files) == 45
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        method = data["provenance"]["method"]
        for key, pred in data["predictions"].items():
            assert _SHA256_RE.match(pred.get("raw_sha256", "")), (path.name, key)
            assert isinstance(pred.get("raw_len"), int) and pred["raw_len"] >= 0, (path.name, key)
            raw = pred["raw"]
            if method == "all_at_once":
                lines = raw.splitlines() if raw else []
                assert all(_AAO_LINE.match(ln) for ln in lines), (path.name, key, raw)
            elif method == "step_by_step":
                lines = raw.split("\n")
                assert lines and all(_SBS_LINE.match(ln) for ln in lines), (path.name, key, raw)
            elif method == "binary_search":
                lines = raw.split("\n")
                assert lines and all(_BS_LINE.match(ln) for ln in lines), (path.name, key, raw)
            else:
                raise AssertionError(f"unexpected method {method!r}")


def test_pre_vote_caches_carry_only_needed_line_and_digests():
    files = [
        ROOT / "data" / "pre" / "llm_judge_method_votes" / "llama-3.3-70b.json",
        ROOT / "data" / "pre" / "gpt_judge_votes" / "crewai.json",
        ROOT / "data" / "pre" / "gpt_judge_votes" / "mcp.json",
        ROOT / "data" / "pre" / "gpt_judge_votes" / "n8n.json",
        ROOT / "paper" / "pre_checks" / "replies" / "llama-3.3-70b.shuffled.json",
        ROOT / "paper" / "pre_checks" / "replies" / "llama-3.3-70b.original-order-rerun.json",
    ]
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for iid, entry in data.items():
            assert _SHA256_RE.match(entry.get("raw_response_sha256", "")), (path.name, iid)
            assert isinstance(entry.get("raw_response_len"), int) and entry["raw_response_len"] >= 0
            raw = entry["raw_response"]
            assert "\n" not in raw and _NEEDED_LINE.match(raw), (path.name, iid, raw)


def test_tool_results_have_no_workstation_paths():
    paths = sorted((ROOT / "tools").glob("*.json"))
    assert paths
    for path in paths:
        assert not _PRIVATE_PATH_RE.search(path.read_text(encoding="utf-8")), path.name


def test_paper_files_have_no_workstation_paths():
    skip = {"upstream", "results", "__pycache__"}
    paths = [p for p in (ROOT / "paper").rglob("*")
             if p.is_file() and p.suffix in {".py", ".md", ".json", ".jsonl", ".csv", ".tex", ".txt"}
             and not skip & set(p.relative_to(ROOT).parts)]
    assert len(paths) > 20
    for path in paths:
        assert not _PRIVATE_PATH_RE.search(path.read_text(encoding="utf-8")), path.relative_to(ROOT)


def test_notice_matches_unresolved_counts():
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "28 CrewAI" in notice and "84 records" in notice
    assert "13 MCP" in notice and "97 records" in notice
    assert "AGPL-3.0.txt" in notice


def test_pyproject_declares_views_extra():
    # Parsed with a regular expression because tomllib needs Python 3.11 and CI also runs 3.10.
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r"(?m)^views\s*=\s*\[(.*?)\]", text)
    assert match, "pyproject.toml has no views extra"
    assert set(re.findall(r'"([^"]+)"', match.group(1))) == {
        "pyarrow", "huggingface_hub", "transformers", "tokenizers", "tiktoken", "jinja2"}
