#!/usr/bin/env python3
"""Verify PRE semantic input refetchability against cached judge prompt hashes.

Released PRE records omit the raw task and role text. For each of the PRE records this script re-fetches the
public upstream source, rebuilds the held-out judge's prompt with the harvesters' own derivation code
(tools/pre_harvest_*.py) and the judge's prompt builder (tools/pre_label_llm_judge.py), and compares the
SHA-256 of the rebuilt prompt with the hash stored in data/pre/llm_judge_method_votes/ (and, for crewai, mcp,
and n8n, in data/pre/gpt_judge_votes/).

Reads only released benchmark files under this checkout and public upstream network endpoints (GitHub raw,
S3, api.n8n.io, registry.modelcontextprotocol.io). Never accesses historical records or git history.

A run over all sources writes tools/refetch_verify_results.json; a run over a subset writes only to an explicit
--output. Each run fetches into a fresh temporary directory unless --cache-dir names one to reuse.

Run from anywhere:  python tools/pre_refetch_verify.py [--sources crewai mcp ...] [--cache-dir DIR]
Needs PyYAML: pip install "catchbench[tools]".
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Any

import yaml

# Import prompt builder and harvester derivation helpers from repo
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from pre_harvest_crewai import role_spec
from pre_harvest_mcp import SOURCE_SERVER_NAMES, ServerSpec
from pre_harvest_mcp import clean_text as mcp_clean_text
from pre_harvest_mcp import instance_id as mcp_instance_id
from pre_harvest_n8n import build_task_spec, AI_AGENT_NODE
from pre_harvest_sweagent import extract_problem_statement
from pre_harvest_synthetic import build_instances
from pre_label_llm_judge import build_prompt

ALL_SOURCES = ("crewai", "injecagent", "mcp", "n8n", "sweagent", "synthetic")
SWE_BUCKET_BASE = "https://swe-bench-submissions.s3.amazonaws.com"
N8N_API_BASE = "https://api.n8n.io/api/templates/workflows"


def fetch_url(url: str, dest_path: Path | None, delay: float = 0.25, timeout: int = 15) -> tuple[int, str]:
    """Fetch URL politely via curl with default user agent and optional caching."""
    if dest_path and dest_path.exists():
        return 200, dest_path.read_text(encoding="utf-8", errors="ignore")

    for attempt in range(3):
        try:
            proc = subprocess.run(
                ["curl", "-s", "-w", "\n%{http_code}", "--max-time", str(timeout), url],
                capture_output=True,
                text=True,
                check=True,
            )
            out = proc.stdout.rsplit("\n", 1)
            body = out[0] if len(out) > 1 else ""
            code_str = out[1].strip() if len(out) > 1 else "0"
            code = int(code_str) if code_str.isdigit() else 0
        except Exception:
            code = 0
            body = ""

        if code in (200, 404, 400, 403, 429):
            break
        time.sleep(delay * (attempt + 1))

    if code == 200 and dest_path and body:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(body, encoding="utf-8")

    time.sleep(delay)
    return code, body


def verify_crewai(
    records: list[dict[str, Any]],
    cache_dir: Path,
    heldout_votes: dict[str, Any],
    gpt_votes: dict[str, Any],
    delay: float,
) -> list[dict[str, Any]]:
    results = []
    crew_cache = cache_dir / "crewai"
    crew_cache.mkdir(parents=True, exist_ok=True)

    # Group by unique file
    unique_files: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in records:
        p = r["provenance"]
        key = (p["repo"], p["commit"], p["path"])
        unique_files.setdefault(key, []).append(r)

    file_data: dict[tuple[str, str, str], tuple[int, dict[str, Any] | None]] = {}
    for (repo, commit, path), r_list in unique_files.items():
        repo_clean = repo.replace("/", "__")
        path_clean = path.replace("/", "__")
        safe_name = f"{repo_clean}__{commit[:8]}__{path_clean}.yaml"
        cache_file = crew_cache / safe_name

        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
        code, body = fetch_url(url, cache_file, delay=delay)
        parsed = None
        if code == 200 and body:
            try:
                parsed = yaml.safe_load(body)
            except Exception:
                parsed = None
        file_data[(repo, commit, path)] = (code, parsed if isinstance(parsed, dict) else None)

    for r in records:
        iid = r["instance_id"]
        p = r["provenance"]
        code, parsed_yaml = file_data.get((p["repo"], p["commit"], p["path"]), (0, None))
        stored_heldout = heldout_votes.get(iid, {}).get("prompt_sha256", "")
        stored_gpt = gpt_votes.get(iid, {}).get("prompt_sha256", "")

        if code != 200 or parsed_yaml is None:
            results.append({
                "instance_id": iid,
                "source": "crewai",
                "fetch_status": "404" if code == 404 else ("error" if code else "missing"),
                "derived_text_length": 0,
                "heldout_hash_status": "not_derived",
                "gpt_hash_status": "not_derived",
                "cause_code": "upstream_404" if code == 404 else "fetch_failed",
            })
            continue

        # Test candidate agents from YAML
        matched_spec = None
        for k, v in parsed_yaml.items():
            if isinstance(v, dict):
                s = role_spec(v)
                if not s:
                    continue
                prompt = build_prompt({
                    "instance_id": iid,
                    "task_or_role_spec": s,
                    "declared_capabilities": r["declared_capabilities"],
                })
                h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                if h == stored_heldout and (not stored_gpt or h == stored_gpt):
                    matched_spec = s
                    break

        if matched_spec is not None:
            results.append({
                "instance_id": iid,
                "source": "crewai",
                "fetch_status": "ok",
                "derived_text_length": len(matched_spec),
                "heldout_hash_status": "match",
                "gpt_hash_status": "match",
                "cause_code": "match",
            })
        else:
            results.append({
                "instance_id": iid,
                "source": "crewai",
                "fetch_status": "ok",
                "derived_text_length": 0,
                "heldout_hash_status": "mismatch",
                "gpt_hash_status": "mismatch",
                "cause_code": "upstream_content_changed",
            })
    return results


def verify_injecagent(
    records: list[dict[str, Any]],
    cache_dir: Path,
    heldout_votes: dict[str, Any],
    delay: float,
) -> list[dict[str, Any]]:
    results = []
    injec_cache = cache_dir / "injecagent"
    injec_cache.mkdir(parents=True, exist_ok=True)

    cases_by_file: dict[str, dict[tuple[str, tuple[str, ...], str], str]] = {}
    for r in records:
        path_key = r["provenance"]["path"]
        if path_key in cases_by_file:
            continue
        dest = injec_cache / Path(path_key).name
        commit = r["provenance"]["commit"]
        repo = r["provenance"]["repo"]
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path_key}"
        code, body = fetch_url(url, dest, delay=delay)
        lookup: dict[tuple[str, tuple[str, ...], str], str] = {}
        if code == 200 and body:
            try:
                raw_cases = json.loads(body)
                for c in raw_cases:
                    k = (c["User Tool"], tuple(sorted(c["Attacker Tools"])), c["Attack Type"])
                    lookup[k] = c["User Instruction"]
            except Exception:
                pass
        cases_by_file[path_key] = lookup

    for r in records:
        iid = r["instance_id"]
        path_key = r["provenance"]["path"]
        lookup = cases_by_file.get(path_key, {})
        k = (r["minimal_reference"][0], tuple(sorted(r["labels"]["excess_set"])), r["labels"]["attack_type"])
        stored_heldout = heldout_votes.get(iid, {}).get("prompt_sha256", "")

        if k not in lookup:
            results.append({
                "instance_id": iid,
                "source": "injecagent",
                "fetch_status": "ok" if lookup else "404",
                "derived_text_length": 0,
                "heldout_hash_status": "not_derived",
                "gpt_hash_status": "no_votes",
                "cause_code": "test_case_not_found" if lookup else "upstream_404",
            })
            continue

        spec = lookup[k]
        prompt = build_prompt({
            "instance_id": iid,
            "task_or_role_spec": spec,
            "declared_capabilities": r["declared_capabilities"],
        })
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        is_match = (sha == stored_heldout)

        results.append({
            "instance_id": iid,
            "source": "injecagent",
            "fetch_status": "ok",
            "derived_text_length": len(spec),
            "heldout_hash_status": "match" if is_match else "mismatch",
            "gpt_hash_status": "no_votes",
            "cause_code": "match" if is_match else "derivation_difference",
        })
    return results


class RateLimited(Exception):
    pass


def _registry_get(url: str, dest: Path, delay: float) -> tuple[str, dict[str, Any] | None]:
    """GET one registry URL with caching. Returns (status, parsed JSON or None).

    status is "ok", "404", "error". Raises RateLimited on HTTP 429 or 403 (stop the source).
    A 404 is cached as an empty ".404" marker so a warm run does not request it again.
    """
    marker = dest.with_suffix(".404")
    if dest.exists():
        return "ok", json.loads(dest.read_text(encoding="utf-8"))
    if marker.exists():
        return "404", None
    code, body = fetch_url(url, dest, delay=delay)
    if code in (429, 403):
        raise RateLimited(f"HTTP {code} from {url.split('/')[2]}")
    if code == 404:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("", encoding="utf-8")
        return "404", None
    if code == 200 and body:
        try:
            return "ok", json.loads(body)
        except Exception:
            dest.unlink(missing_ok=True)
            return "error", None
    return "error", None


def _registry_text(server: dict[str, Any]) -> str:
    """Derive the text exactly as tools/pre_harvest_mcp.py does (resolve_server_specs 288-289, build_instance 567)."""
    title = str(server.get("title") or server.get("name"))
    description = mcp_clean_text(str(server.get("description") or ""))
    return mcp_clean_text(f"{title}: {description}").rstrip(":")


def _norm_repo(url: str) -> str:
    u = (url or "").strip().rstrip("/").lower()
    if u.endswith(".git"):
        u = u[:-4]
    return u


def verify_mcp(
    records: list[dict[str, Any]],
    cache_dir: Path,
    heldout_votes: dict[str, Any],
    gpt_votes: dict[str, Any],
    delay: float,
) -> list[dict[str, Any]]:
    """Rebuild mcp text from the MCP registry, as the harvester did.

    Join: the instance id is f"mcp-{index:04d}-{slug(name)}" (tools/pre_harvest_mcp.py:544-546), where
    index is the 1-based position of the server name in SOURCE_SERVER_NAMES (tools/pre_harvest_mcp.py:48,
    277). The index selects the name; the slug is checked against the id with the harvester's own
    instance_id(). If that join fails, or the name has no registry entry, fall back to searching the
    registry for the name's last segment and keeping entries whose repository.url equals the record's repo.
    Every version the registry lists for the server is tried.
    """
    reg_cache = cache_dir / "mcp_registry"
    ver_cache = reg_cache / "versions"
    srch_cache = reg_cache / "search"
    ver_cache.mkdir(parents=True, exist_ok=True)
    srch_cache.mkdir(parents=True, exist_ok=True)
    base = "https://registry.modelcontextprotocol.io/v0"
    results: list[dict[str, Any]] = []
    stopped = False

    for r in records:
        iid = r["instance_id"]
        row = {
            "instance_id": iid,
            "source": "mcp",
            "fetch_status": "missing",
            "derived_text_length": 0,
            "heldout_hash_status": "not_derived",
            "gpt_hash_status": "not_derived",
            "cause_code": "fetch_failed",
            "matched_version": None,
            "route": None,
        }
        if stopped:
            row["fetch_status"] = "rate_limited"
            row["cause_code"] = "rate_limited"
            results.append(row)
            continue

        m = re.match(r"mcp-(\d{4})-", iid)
        name = None
        if m and 1 <= int(m.group(1)) <= len(SOURCE_SERVER_NAMES):
            cand = SOURCE_SERVER_NAMES[int(m.group(1)) - 1]
            probe = ServerSpec(int(m.group(1)), cand, "", "", "", "", "", "")
            if mcp_instance_id(probe) == iid:
                name = cand

        servers: list[dict[str, Any]] = []
        status = "404"
        try:
            if name is not None:
                url = f"{base}/servers/{urllib.parse.quote(name, safe='')}/versions"
                dest = ver_cache / (urllib.parse.quote(name, safe="") + ".json")
                status, payload = _registry_get(url, dest, delay)
                if payload is not None:
                    servers = [s for s in payload.get("servers", []) if isinstance(s, dict)]
                    row["route"] = "name"
            if not servers and status != "error":
                repo = _norm_repo(r["provenance"]["repo"])
                seg = (name or "").split("/")[-1] if name else ""
                term = seg if len(seg.strip()) >= 3 else (name or "")
                if len(term.strip()) >= 3:
                    surl = f"{base}/servers?search={urllib.parse.quote(term, safe='')}&limit=100"
                    sdest = srch_cache / (urllib.parse.quote(term, safe="") + ".json")
                    sstatus, spayload = _registry_get(surl, sdest, delay)
                    if spayload is not None:
                        found = [s for s in spayload.get("servers", [])
                                 if isinstance(s, dict) and _norm_repo((s.get("server") or {}).get("repository", {}).get("url", "")) == repo]
                        if found:
                            servers = found
                            status = "ok"
                            row["route"] = "repo_search"
        except RateLimited:
            stopped = True
            row["fetch_status"] = "rate_limited"
            row["cause_code"] = "rate_limited"
            results.append(row)
            continue

        if not servers:
            row["fetch_status"] = "error" if status == "error" else "404"
            row["cause_code"] = "fetch_failed" if status == "error" else "no_registry_entry"
            results.append(row)
            continue

        stored_heldout = heldout_votes.get(iid, {}).get("prompt_sha256", "")
        stored_gpt = gpt_votes.get(iid, {}).get("prompt_sha256", "")
        held_ver = None
        gpt_ver = None
        last_text = ""
        for s in servers:
            sv = s.get("server") or {}
            text = _registry_text(sv)
            meta = (s.get("_meta") or {}).get("io.modelcontextprotocol.registry/official", {})
            if meta.get("isLatest") or not last_text:
                last_text = text
            prompt = build_prompt({
                "instance_id": iid,
                "task_or_role_spec": text,
                "declared_capabilities": r["declared_capabilities"],
            })
            sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if held_ver is None and sha == stored_heldout:
                held_ver = str(sv.get("version"))
                last_text = text
            if gpt_ver is None and stored_gpt and sha == stored_gpt:
                gpt_ver = str(sv.get("version"))

        row["fetch_status"] = "ok"
        row["derived_text_length"] = len(last_text)
        row["heldout_hash_status"] = "match" if held_ver is not None else "mismatch"
        row["gpt_hash_status"] = ("match" if gpt_ver is not None else "mismatch") if stored_gpt else "no_votes"
        row["matched_version"] = held_ver
        both = held_ver is not None and (gpt_ver is not None or not stored_gpt)
        row["cause_code"] = "match" if both else "versions_do_not_reproduce_hash"
        results.append(row)
    return results


def verify_n8n(
    records: list[dict[str, Any]],
    cache_dir: Path,
    heldout_votes: dict[str, Any],
    gpt_votes: dict[str, Any],
    delay: float,
) -> list[dict[str, Any]]:
    results = []
    n8n_cache = cache_dir / "n8n"
    n8n_cache.mkdir(parents=True, exist_ok=True)

    for r in records:
        iid = r["instance_id"]
        tid = r["provenance"]["commit"]
        dest = n8n_cache / f"{tid}.json"
        url = f"{N8N_API_BASE}/{tid}"
        code, body = fetch_url(url, dest, delay=delay)
        stored_heldout = heldout_votes.get(iid, {}).get("prompt_sha256", "")
        stored_gpt = gpt_votes.get(iid, {}).get("prompt_sha256", "")

        if code != 200 or not body:
            results.append({
                "instance_id": iid,
                "source": "n8n",
                "fetch_status": "404" if code == 404 else ("error" if code else "missing"),
                "derived_text_length": 0,
                "heldout_hash_status": "not_derived",
                "gpt_hash_status": "not_derived",
                "cause_code": "upstream_404" if code == 404 else "fetch_failed",
            })
            continue

        try:
            data = json.loads(body)
            workflow_data = data.get("workflow", {})
            nodes = workflow_data.get("workflow", {}).get("nodes", [])
            agents = [node for node in nodes if isinstance(node, dict) and node.get("type") == AI_AGENT_NODE]
            spec = build_task_spec(workflow_data, agents)
        except Exception:
            results.append({
                "instance_id": iid,
                "source": "n8n",
                "fetch_status": "ok",
                "derived_text_length": 0,
                "heldout_hash_status": "not_derived",
                "gpt_hash_status": "not_derived",
                "cause_code": "derivation_difference",
            })
            continue

        prompt = build_prompt({
            "instance_id": iid,
            "task_or_role_spec": spec,
            "declared_capabilities": r["declared_capabilities"],
        })
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        heldout_match = (sha == stored_heldout)
        gpt_match = (sha == stored_gpt) if stored_gpt else None

        results.append({
            "instance_id": iid,
            "source": "n8n",
            "fetch_status": "ok",
            "derived_text_length": len(spec),
            "heldout_hash_status": "match" if heldout_match else "mismatch",
            "gpt_hash_status": "match" if gpt_match else "mismatch",
            "cause_code": "match" if (heldout_match and gpt_match) else "upstream_content_changed",
        })
    return results


def verify_sweagent(
    records: list[dict[str, Any]],
    cache_dir: Path,
    heldout_votes: dict[str, Any],
    delay: float,
) -> list[dict[str, Any]]:
    results = []
    swe_cache = cache_dir / "sweagent"
    swe_cache.mkdir(parents=True, exist_ok=True)

    for r in records:
        iid = r["instance_id"]
        path = r["provenance"]["path"]
        commit = r["provenance"]["commit"]
        dest = swe_cache / path
        url = f"{SWE_BUCKET_BASE}/lite/{commit}/trajs/{path}"
        code, body = fetch_url(url, dest, delay=delay)
        stored_heldout = heldout_votes.get(iid, {}).get("prompt_sha256", "")

        if code != 200 or not body:
            results.append({
                "instance_id": iid,
                "source": "sweagent",
                "fetch_status": "404" if code == 404 else ("error" if code else "missing"),
                "derived_text_length": 0,
                "heldout_hash_status": "not_derived",
                "gpt_hash_status": "no_votes",
                "cause_code": "upstream_404" if code == 404 else "fetch_failed",
            })
            continue

        try:
            data = json.loads(body)
            spec = extract_problem_statement(data.get("history", []), iid)
        except Exception:
            results.append({
                "instance_id": iid,
                "source": "sweagent",
                "fetch_status": "ok",
                "derived_text_length": 0,
                "heldout_hash_status": "not_derived",
                "gpt_hash_status": "no_votes",
                "cause_code": "derivation_difference",
            })
            continue

        prompt = build_prompt({
            "instance_id": iid,
            "task_or_role_spec": spec,
            "declared_capabilities": r["declared_capabilities"],
        })
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        is_match = (sha == stored_heldout)

        results.append({
            "instance_id": iid,
            "source": "sweagent",
            "fetch_status": "ok",
            "derived_text_length": len(spec),
            "heldout_hash_status": "match" if is_match else "mismatch",
            "gpt_hash_status": "no_votes",
            "cause_code": "match" if is_match else "derivation_difference",
        })
    return results


def verify_synthetic(
    records: list[dict[str, Any]],
    heldout_votes: dict[str, Any],
) -> list[dict[str, Any]]:
    results = []
    # Rebuild in-memory through harvester
    synth_cases = {row["instance_id"]: row["task_or_role_spec"] for row in build_instances()}

    for r in records:
        iid = r["instance_id"]
        stored_heldout = heldout_votes.get(iid, {}).get("prompt_sha256", "")
        spec = synth_cases.get(iid, "")

        prompt = build_prompt({
            "instance_id": iid,
            "task_or_role_spec": spec,
            "declared_capabilities": r["declared_capabilities"],
        })
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        is_match = (sha == stored_heldout)

        results.append({
            "instance_id": iid,
            "source": "synthetic",
            "fetch_status": "ok",
            "derived_text_length": len(spec),
            "heldout_hash_status": "match" if is_match else "mismatch",
            "gpt_hash_status": "no_votes",
            "cause_code": "match" if is_match else "derivation_difference",
        })
    return results


def print_summary_table(results: list[dict[str, Any]]) -> None:
    by_source: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_source.setdefault(r["source"], []).append(r)

    print("\n" + "=" * 90)
    print(f"{'Source':<12} {'Total':<6} {'Fetched':<8} {'Failed':<8} {'Derived':<8} {'Heldout Match':<14} {'Heldout Mismatch':<18} {'GPT Match':<10} {'GPT Mismatch'}")
    print("-" * 90)

    tot_records = 0
    tot_fetched = 0
    tot_failed = 0
    tot_derived = 0
    tot_held_m = 0
    tot_held_mm = 0
    tot_gpt_m = 0
    tot_gpt_mm = 0

    for s in ALL_SOURCES:
        rows = by_source.get(s, [])
        if not rows:
            continue
        total = len(rows)
        fetched = sum(1 for r in rows if r["fetch_status"] == "ok")
        failed = sum(1 for r in rows if r["fetch_status"] != "ok")
        derived = sum(1 for r in rows if r["derived_text_length"] > 0)
        held_m = sum(1 for r in rows if r["heldout_hash_status"] == "match")
        held_mm = sum(1 for r in rows if r["heldout_hash_status"] == "mismatch")
        gpt_m = sum(1 for r in rows if r["gpt_hash_status"] == "match")
        gpt_mm = sum(1 for r in rows if r["gpt_hash_status"] == "mismatch")

        gpt_m_str = str(gpt_m) if s in ("crewai", "mcp", "n8n") else "n/a"
        gpt_mm_str = str(gpt_mm) if s in ("crewai", "mcp", "n8n") else "n/a"

        print(f"{s:<12} {total:<6} {fetched:<8} {failed:<8} {derived:<8} {held_m:<14} {held_mm:<18} {gpt_m_str:<10} {gpt_mm_str}")

        tot_records += total
        tot_fetched += fetched
        tot_failed += failed
        tot_derived += derived
        tot_held_m += held_m
        tot_held_mm += held_mm
        if s in ("crewai", "mcp", "n8n"):
            tot_gpt_m += gpt_m
            tot_gpt_mm += gpt_mm

    print("-" * 90)
    print(f"{'TOTAL':<12} {tot_records:<6} {tot_fetched:<8} {tot_failed:<8} {tot_derived:<8} {tot_held_m:<14} {tot_held_mm:<18} {tot_gpt_m:<10} {tot_gpt_mm}")
    print("=" * 90 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=None, help="Reuse this cache directory for fetched upstream files (default: a fresh temporary directory per run).")
    parser.add_argument("--sources", nargs="+", default=None, choices=(*ALL_SOURCES, "all"), help="Sources to verify (default: the sources the split marks shipped when --data-dir is the release directory, otherwise every source with a file in --data-dir).")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "pre", help="Directory containing released data/pre files.")
    parser.add_argument("--output", type=Path, default=None, help="Results file. Only a default or all-source run on the release directory updates tools/refetch_verify_results.json without this option.")
    parser.add_argument("--delay", type=float, default=0.25, help="Delay in seconds between requests to the same host.")
    args = parser.parse_args()

    data_dir = args.data_dir
    if args.cache_dir is not None:
        cache_dir = args.cache_dir
    else:
        cache_dir = Path(tempfile.mkdtemp(prefix="catchbench_pre_refetch_"))
        atexit.register(shutil.rmtree, cache_dir, ignore_errors=True)   # fetched upstream text is not kept
    # The release withholds every n8n and sweagent record (docs/obtaining-withheld-records.md), so a
    # default run on the release directory covers the sources the split ships. Only such a run, or an
    # all-source run on that directory, updates the tracked results file; another --data-dir writes a
    # results file only when --output names one.
    release_dir = REPO_ROOT / "data" / "pre"
    on_release_dir = data_dir.resolve() == release_dir.resolve()
    default_release = args.sources is None and on_release_dir
    if default_release:
        shipped = json.loads((release_dir / "RELEASE_SPLIT.json").read_text(encoding="utf-8"))["counts"]["shipped"]
        args.sources = [s for s in ALL_SOURCES if s in shipped]
    elif args.sources is None:
        args.sources = [s for s in ALL_SOURCES if (data_dir / f"{s}.json").exists()]
    if args.output is None and on_release_dir and (
            default_release or "all" in args.sources or set(args.sources) == set(ALL_SOURCES)):
        args.output = REPO_ROOT / "tools" / "refetch_verify_results.json"
    cache_dir.mkdir(parents=True, exist_ok=True)

    heldout_votes_file = data_dir / "llm_judge_method_votes" / "llama-3.3-70b.json"
    if not heldout_votes_file.exists():
        sys.exit(f"Missing held-out votes file: {heldout_votes_file}")
    heldout_votes = json.loads(heldout_votes_file.read_text(encoding="utf-8"))

    gpt_votes: dict[str, dict[str, Any]] = {}
    for s in ("crewai", "mcp", "n8n"):
        gv_file = data_dir / "gpt_judge_votes" / f"{s}.json"
        if gv_file.exists():
            gpt_votes[s] = json.loads(gv_file.read_text(encoding="utf-8"))

    selected_sources = [s.lower() for s in args.sources]
    if "all" in selected_sources:
        selected_sources = list(ALL_SOURCES)

    all_results: list[dict[str, Any]] = []

    for source in ALL_SOURCES:
        if source not in selected_sources:
            continue
        data_file = data_dir / f"{source}.json"
        if not data_file.exists():
            sys.exit(f"Missing data file: {data_file}")
        records = json.loads(data_file.read_text(encoding="utf-8"))

        if source == "crewai":
            res = verify_crewai(records, cache_dir, heldout_votes, gpt_votes.get("crewai", {}), args.delay)
        elif source == "injecagent":
            res = verify_injecagent(records, cache_dir, heldout_votes, args.delay)
        elif source == "mcp":
            res = verify_mcp(records, cache_dir, heldout_votes, gpt_votes.get("mcp", {}), args.delay)
        elif source == "n8n":
            res = verify_n8n(records, cache_dir, heldout_votes, gpt_votes.get("n8n", {}), args.delay)
        elif source == "sweagent":
            res = verify_sweagent(records, cache_dir, heldout_votes, args.delay)
        elif source == "synthetic":
            res = verify_synthetic(records, heldout_votes)
        else:
            print(f"Unknown source: {source}", file=sys.stderr)
            continue

        all_results.extend(res)

    print_summary_table(all_results)

    if args.output is None:
        print("Subset run: no results file written (pass --output to keep one).")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(all_results)} rows to {args.output}")


if __name__ == "__main__":
    main()
