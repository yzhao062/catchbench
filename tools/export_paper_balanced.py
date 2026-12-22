"""Rebuild ``paper/data`` and ``paper/golden`` for the repository-balanced SWE-Gym board.

Every judge rescored the balanced board, and the experiments wrote the results to a parallel
tree (``results/balanced/``) whose tau-bench parts equal the original files. This script reads that tree and
writes the replay's inputs and golden files the way ``tools/export_paper_scores.py`` and
``tools/export_request_hashes.py`` did for the first board:

- the six judges' scalar answers from ``results/balanced/merged/`` (tau-bench rows are the cached ones);
- the reader scores, reader results, ``a9_results.json`` and the fold file from the balanced tree;
- ``c2_lengths.json`` and ``request_hashes.json.gz``: SWE-Gym rows from the balanced request manifests and the
  request store, tau-bench rows kept from the shipped files;
- ``historical_refs.json``: ``pre_gemini_r3`` from the balanced five-judge R3 run, which the replay's a1b checks
  compare against on both corpora as the original did (its tau-bench part equals the first board's);
  ``paper_r3_five_judges`` is kept, since f1 reads only its tau-bench Task 4 cells;
- the seven golden files from the balanced results (items a and d sliced as before), and the eighth,
  alert_reference.json, computed from the data written above.

    python tools/export_paper_balanced.py --experiments /path/to/experiments/catchbench-impact
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import export_paper_scores as EPS  # noqa: E402
from paper.views.check_hashes import read_answer_hashes  # noqa: E402

DATA = ROOT / "paper" / "data"
GOLDEN = ROOT / "paper" / "golden"
BAL = "results/balanced"
TAG = "gpt62sol_claudeopus55_gemini4neon_gptoss120b_mistral2506_qwen35_27b"
JUDGE_FILES = {
    "gpt62sol": f"{BAL}/merged/frontier_gpt62sol.jsonl",
    "claudeopus55": f"{BAL}/merged/frontier_claudeopus55.jsonl",
    "gemini4neon": f"{BAL}/merged/frontier_gemini4neon.jsonl",
    "qwen35_27b": f"{BAL}/merged/open_qwen35_27b.jsonl",
    "gptoss120b": f"{BAL}/merged/open_gptoss120b.jsonl",
    "mistral2506": f"{BAL}/merged/open_mistral2506.jsonl",
}
MANIFESTS = {slug: f"{BAL}/manifest_{slug}.jsonl" for slug in JUDGE_FILES}
COPIED = {
    "strict_structural.json": f"{BAL}/g0/strict_structural.json",
    "r2_scores.jsonl": f"{BAL}/r2/r2_scores.jsonl",
    "r2_c2_scores.jsonl": f"{BAL}/r2/r2_c2_scores.jsonl",
    "r5_scores.jsonl": f"{BAL}/r5/r5_scores.jsonl",
    "r2_results.json": f"{BAL}/r2/r2_results.json",
    "r2_c2_results.json": f"{BAL}/r2/r2_c2_results.json",
    "a9_results.json": f"{BAL}/r3/a9_results.json",
    "folds.json": "results/folds_balanced.json",
}
GOLDEN_COPIED = {
    "r3_six_judges.json": f"{BAL}/r3/r3_results_{TAG}.json",
    "m2_six_judges.json": f"{BAL}/r3/m2_results_{TAG}.json",
    "m3_readers.json": f"{BAL}/r3/m3_readers.json",
    "f1_results.json": f"{BAL}/f1/f1_results.json",
    "a1b_results.json": f"{BAL}/r3/a1b_results.json",
}
PRE_GEMINI_R3 = f"{BAL}/r3/r3_results_gpt62sol_claudeopus55_gptoss120b_mistral2506_qwen35_27b.json"
from paper.extra_a import SLICE_NOTE as NOTE_A  # noqa: E402
from paper.extra_d import SLICE_NOTE as NOTE_D  # noqa: E402

SLICE_NOTES = {"a": NOTE_A, "d": NOTE_D}


def swegym_c2_rows(x: Path) -> tuple[list[list], dict[str, str], dict[str, str]]:
    """[corpus, run_key, o200k_base, chars] SWE-Gym rows from the frontier manifests and the request store."""
    per_model, manifest_shas = {}, {}
    for slug in EPS.FRONTIER_SLUGS:
        src = x / MANIFESTS[slug]
        manifest_shas[slug] = EPS.sha256(src)
        rows = {}
        for raw in open(src, "rb"):
            r = json.loads(raw)
            if r.get("view") != "C2":
                continue
            if r["corpus"] != "swegym":
                raise ValueError(f"{src}: unexpected corpus {r['corpus']}")
            key = (r["corpus"], r["run_key"])
            if key in rows:
                raise ValueError(f"duplicate C2 row {key} in {src}")
            rows[key] = r
        per_model[slug] = rows
    ref = per_model[EPS.FRONTIER_SLUGS[0]]
    for other in EPS.FRONTIER_SLUGS[1:]:
        if set(ref) != set(per_model[other]):
            raise ValueError(f"C2 manifest keys differ: {other}")
        for k in ref:
            if ref[k]["request_sha256"] != per_model[other][k]["request_sha256"]:
                raise ValueError(f"C2 manifests disagree at {k}: {other}")
    out, req_shas = [], {}
    for corpus, run_key in sorted(ref):
        r = ref[(corpus, run_key)]
        sha = r["request_sha256"]
        req_path = x / "results" / "requests" / sha[:2] / f"{sha}.json"
        req_shas[sha] = EPS.sha256(req_path)
        u = json.loads(req_path.read_text(encoding="utf-8"))["messages"][1]["content"]
        if not (u.startswith(EPS.R3_USER_PREFIX) and u.endswith(EPS.R3_USER_SUFFIX)):
            raise ValueError(f"unexpected C2 request wrapper for {corpus}/{run_key}")
        out.append([corpus, run_key, int(r["token_counts"]["o200k_base"]),
                    len(u[len(EPS.R3_USER_PREFIX):-len(EPS.R3_USER_SUFFIX)])])
    return out, manifest_shas, req_shas


def request_hash_rows(x: Path) -> list[list]:
    """tau-bench rows from the shipped file, SWE-Gym rows from the six balanced manifests (one request per identity)."""
    shipped = json.loads(gzip.open(DATA / "request_hashes.json.gz").read())
    rows = [r for r in shipped if r[0] == "taubench"]
    seen: dict[tuple, str] = {}
    for slug, rel in MANIFESTS.items():
        for corpus, view, k, run_key, sha in read_answer_hashes(x / rel):
            if corpus != "swegym":
                raise ValueError(f"{rel}: unexpected corpus {corpus}")
            ident = (corpus, view, k, run_key)
            if seen.setdefault(ident, sha) != sha:
                raise SystemExit(f"two different requests for {ident}")
    rows += [[*ident, sha] for ident, sha in seen.items()]
    return sorted(rows, key=lambda r: (r[0], r[1], str(r[2]), r[3]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", required=True, type=Path)
    x = ap.parse_args().experiments.resolve()
    manifest = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["board"] = {"swegym": "repository-balanced (results/swegym_balanced_keys.json)",
                         "source_tree": BAL}
    for name, rel in JUDGE_FILES.items():
        rows = EPS.export_judge(x / rel)
        payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
        with gzip.GzipFile(DATA / "judges" / f"{name}.json.gz", "wb", mtime=0) as fh:
            fh.write(payload)
        manifest["judges"][name] = {"source": rel, "source_sha256": EPS.sha256(x / rel), "rows": len(rows),
                                    "payload_sha256": hashlib.sha256(payload).hexdigest()}
        print(f"{name}: {len(rows)} rows")
    for dst_name, rel in COPIED.items():
        shutil.copyfile(x / rel, DATA / dst_name)
        manifest["copied"][dst_name] = {"source": rel, "sha256": EPS.sha256(DATA / dst_name)}
    shipped_c2 = json.loads((DATA / "c2_lengths.json").read_text(encoding="utf-8"))
    swe_rows, manifest_shas, req_shas = swegym_c2_rows(x)
    c2_rows = sorted([r for r in shipped_c2["rows"] if r[0] == "taubench"] + swe_rows, key=lambda r: (r[0], r[1]))
    c2_payload = {"schema": 1, "fields": ["corpus", "run_key", "o200k_base", "chars"], "rows": c2_rows}
    (DATA / "c2_lengths.json").write_text(json.dumps(c2_payload, separators=(",", ":")), encoding="utf-8")
    c2 = manifest["c2_lengths"]
    c2.update(rows=len(c2_rows), sha256=EPS.sha256(DATA / "c2_lengths.json"))
    c2["sources_swegym"] = {slug: {"source": MANIFESTS[slug], "sha256": manifest_shas[slug]}
                            for slug in EPS.FRONTIER_SLUGS}
    c2["requests_sha256_swegym"] = hashlib.sha256(
        "\n".join(f"{s}:{r}" for s, r in sorted(req_shas.items())).encode("utf-8")).hexdigest()
    print(f"c2_lengths: {len(c2_rows)} rows ({len(swe_rows)} SWE-Gym)")
    hrows = request_hash_rows(x)
    payload = json.dumps(hrows, separators=(",", ":")).encode("utf-8")
    with gzip.GzipFile(DATA / "request_hashes.json.gz", "wb", mtime=0) as fh:
        fh.write(payload)
    print(f"request_hashes: {len(hrows)} identities")
    # The combined C2 digest by the recipe of export_paper_scores.py, over the C2 requests of both corpora (it
    # reproduces 0.1.4's value from 0.1.4's request hashes).
    c2_shas = sorted({row[4] for row in hrows if row[1] == "C2"})
    c2["requests_sha256"] = hashlib.sha256("\n".join(
        f"{sha}:{EPS.sha256(x / 'results' / 'requests' / sha[:2] / f'{sha}.json')}" for sha in c2_shas
    ).encode("utf-8")).hexdigest()
    refs = json.loads((DATA / "historical_refs.json").read_text(encoding="utf-8"))
    refs["pre_gemini_r3"] = EPS.pre_gemini_refs(json.loads((x / PRE_GEMINI_R3).read_text(encoding="utf-8")))
    refs["sources"]["pre_gemini_r3"] = {"source": PRE_GEMINI_R3, "sha256": EPS.sha256(x / PRE_GEMINI_R3)}
    (DATA / "historical_refs.json").write_text(json.dumps(refs, indent=1) + "\n", encoding="utf-8")
    manifest["historical_refs"] = {"file": "historical_refs.json", "sha256": EPS.sha256(DATA / "historical_refs.json"),
                                   "sources": refs["sources"]}
    print("historical_refs: pre_gemini_r3 from the balanced five-judge run")
    (DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    for name, rel in GOLDEN_COPIED.items():
        shutil.copyfile(x / rel, GOLDEN / name)
    extra = json.loads((x / BAL / "r3" / "extra_numbers.json").read_text(encoding="utf-8"))
    for item in "ad":
        (GOLDEN / f"extra_numbers_{item}.json").write_text(
            json.dumps({"_note": SLICE_NOTES[item], item: extra[item]}, indent=1) + "\n", encoding="utf-8")
    # The eighth golden file has no experiments-side original: it is computed from the data written above.
    from paper import alert_reference
    from paper.replay import JUDGE_ORDER
    (GOLDEN / "alert_reference.json").write_text(
        json.dumps(alert_reference.build(list(JUDGE_ORDER)), indent=1) + "\n", encoding="utf-8")
    print("golden: 8 files")


if __name__ == "__main__":
    main()
