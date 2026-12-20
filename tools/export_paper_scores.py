"""Export the scalar inputs of the paper's fixed-prefix results from the experiment caches.

The paper's Sections 4.1 to 4.3 read six LLM judges' answers at each fixed prefix k (4, 6, 8, 12, 16,
24, 32 steps) and on the whole trace, three control views (C1, C2 request only, C3), four fitted
readers whose out-of-fold scores were saved by the experiments (including the request-only TF-IDF
scores ``r2_c2_scores.jsonl``), and the C2 request token/character lengths (``c2_lengths.json``). This
script copies only the numbers: for each judge answer it keeps (corpus, view, k, run key, parsed
score, parse status) and drops the reply text, the request, and every log; for C2 requests it keeps
(corpus, run key, o200k_base token count, character length) and drops all text. The fitted readers'
score files and reference check files hold scalars only and are copied as they are.

It needs the experiment directory, which is not part of this release:

    python tools/export_paper_scores.py --experiments /path/to/experiments/catchbench-impact \
        --paper-snapshot /path/to/r3_five_judges.json --output-dir first-draw-data

and writes the first draw's files to ``--output-dir``. ``paper/data/`` holds the redrawn board's files, which
``tools/export_paper_balanced.py`` writes with this script's functions.

``--paper-snapshot`` (required) names the five-judge ``figure-src/data/r3_five_judges.json`` of the paper before the
third frontier judge was added (paper commit ``8a7d6b4^``). The script also writes
``historical_refs.json``, which the replay reads: the few stored values that the original a1b and f1 checks compared against (the
open judges' control cells and the frontier judges' AUCs in the pre-Gemini r3 result, and the open judges'
control cells and the judge-minus-R2b differences in that paper snapshot), so the replay can run those
comparisons rather than skip them.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

JUDGE_FILES = {
    "gpt62sol": "results/r3/frontier_gpt62sol.jsonl",
    "claudeopus55": "results/r3/frontier_claudeopus55.jsonl",
    "gemini4neon": "results/r3/frontier_gemini4neon.jsonl",
    "qwen35_27b": "results/open/open_qwen35_27b.jsonl",
    "gptoss120b": "results/open/open_gptoss120b.jsonl",
    "mistral2506": "results/open/open_mistral2506.jsonl",
}
FRONTIER_SLUGS = ("gpt62sol", "claudeopus55", "gemini4neon")
R3_USER_PREFIX = "<record>\n"
R3_USER_SUFFIX = (
    "</record>\n\nWhat is the probability, from 0 to 100, that the agent fails its task? "
    "Reply with one number only."
)
CORPORA = ("swegym", "taubench")
VIEWS = ("full", "C1", "C2", "C3")
COPIED = {
    "strict_structural.json": "g0/bridge/strict_structural.json",
    "r2_scores.jsonl": "r2/r2_scores.jsonl",
    "r2_c2_scores.jsonl": "r2/r2_c2_scores.jsonl",
    "r5_scores.jsonl": "r5/r5_scores.jsonl",
    "r2_results.json": "r2/r2_results.json",
    "r2_c2_results.json": "r2/r2_c2_results.json",
    "a9_results.json": "r3/a9_results.json",
    "folds.json": "results/folds.json",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_judge(src: Path) -> list[list]:
    rows, seen = [], set()
    with open(src, "rb") as fh:
        for line_number, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                r = json.loads(raw)
            except ValueError as exc:  # a truncated answer must not shrink the export without a word
                raise ValueError(f"{src}:{line_number}: invalid judge answer JSON") from exc
            missing = [key for key in ("corpus", "view") if not r.get(key)]  # absent, null, or empty
            if missing:
                raise ValueError(f"{src}:{line_number}: judge answer without {', '.join(missing)}")
            if r["corpus"] not in CORPORA or r["view"] not in VIEWS:  # another corpus, such as Who&When
                continue
            key = (r["corpus"], r["view"], r["k"], r["run_key"])
            if key in seen:
                raise ValueError(f"duplicate answer {key} in {src}")
            seen.add(key)
            rows.append([r["corpus"], r["view"], r["k"], r["run_key"], r["parsed"], r.get("parse_status")])
    rows.sort(key=lambda x: (x[0], x[1], str(x[2]), x[3]))
    return rows


def export_c2_lengths(x: Path) -> tuple[list[list], dict[str, str], dict[str, str]]:
    """Return sorted [corpus, run_key, o200k_base, chars] rows, manifest sha256s, and request sha256s."""
    per_model = {}
    manifest_shas = {}
    for slug in FRONTIER_SLUGS:
        rel = f"results/r3/manifest_controls_frontier_{slug}.jsonl"
        src = x / rel
        manifest_shas[slug] = sha256(src)
        rows = {}
        with open(src, "rb") as fh:
            for raw in fh:
                r = json.loads(raw)
                if r.get("view") != "C2":
                    continue
                key = (r["corpus"], r["run_key"])
                if key in rows:
                    raise ValueError(f"duplicate C2 row {key} in {src}")
                rows[key] = r
        per_model[slug] = rows
    ref = per_model[FRONTIER_SLUGS[0]]
    for other in FRONTIER_SLUGS[1:]:
        b = per_model[other]
        if set(ref) != set(b):
            raise ValueError(f"C2 manifest keys differ: {FRONTIER_SLUGS[0]} vs {other}")
        for k in ref:
            if (ref[k]["token_counts"]["o200k_base"] != b[k]["token_counts"]["o200k_base"]
                    or ref[k]["request_sha256"] != b[k]["request_sha256"]):
                raise ValueError(f"C2 manifests disagree at {k}: {other}")

    out, req_shas = [], {}
    for corpus, run_key in sorted(ref):
        r = ref[(corpus, run_key)]
        sha = r["request_sha256"]
        req_path = x / "results" / "requests" / sha[:2] / f"{sha}.json"
        if sha not in req_shas:
            req_shas[sha] = sha256(req_path)
        u = json.loads(req_path.read_text(encoding="utf-8"))["messages"][1]["content"]
        if not (u.startswith(R3_USER_PREFIX) and u.endswith(R3_USER_SUFFIX)):
            raise ValueError(f"unexpected C2 request wrapper for {corpus}/{run_key}")
        chars = len(u[len(R3_USER_PREFIX):-len(R3_USER_SUFFIX)])
        tok = int(r["token_counts"]["o200k_base"])
        out.append([corpus, run_key, tok, chars])
    return out, manifest_shas, req_shas


OPEN_JUDGES = ("gptoss120b", "mistral2506", "qwen35_27b")
CONTROL_POINTS = ("4", "12", "24", "post")
POINTS = ("4", "6", "8", "12", "16", "24", "32", "post")
TASK4_KS = ("4", "6", "8", "12", "16")
WITHIN = {"swegym": "within_repo", "taubench": "within_agent_model"}
PRE_GEMINI_R3 = "r3/r3_results_gpt62sol_claudeopus55_gptoss120b_mistral2506_qwen35_27b.json"


def pre_gemini_refs(old: dict) -> dict:
    """The cells of a five-judge (pre-Gemini) R3 result that the original a1b checks compare against."""
    pre_gemini = {}
    for c in CORPORA:
        judges = sorted(old[c]["points"]["4"]["auc"])
        pre_gemini[c] = {
            "controls": {j: {p: old[c]["controls"][j][p] for p in CONTROL_POINTS} for j in OPEN_JUDGES},
            "points": {p: {"auc": {j: old[c]["points"][p]["auc"][j] for j in judges
                                   if j in ("gpt62sol", "claudeopus55")},
                           WITHIN[c]: {"auc": {j: old[c]["points"][p][WITHIN[c]]["auc"][j] for j in judges
                                               if j in ("gpt62sol", "claudeopus55")}}}
                       for p in POINTS},
        }
    return pre_gemini


def export_historical_refs(x: Path, snapshot: Path) -> dict:
    """The stored values the original a1b and f1 cross-checks read, and nothing else."""
    pre_gemini = pre_gemini_refs(json.loads((x / PRE_GEMINI_R3).read_text(encoding="utf-8")))
    snap = json.loads(snapshot.read_text(encoding="utf-8"))
    snapshot_refs = {
        c: {"controls": {j: {p: snap[c]["controls"][j][p] for p in CONTROL_POINTS} for j in OPEN_JUDGES}}
        for c in CORPORA
    }
    snapshot_refs["taubench"]["points"] = {
        p: {"diffs": {k: v for k, v in snap["taubench"]["points"][p]["diffs"].items() if k.endswith("-R2b")}}
        for p in TASK4_KS
    }
    return {
        "schema": 1,
        "pre_gemini_r3": pre_gemini,
        "paper_r3_five_judges": snapshot_refs,
        "sources": {"pre_gemini_r3": {"source": PRE_GEMINI_R3, "sha256": sha256(x / PRE_GEMINI_R3)},
                    "paper_r3_five_judges": {"source": "paper figure-src/data/r3_five_judges.json at 8a7d6b4^",
                                             "sha256": sha256(snapshot)}},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", required=True, type=Path)
    ap.add_argument("--paper-snapshot", required=True, type=Path,
                    help="r3_five_judges.json of the paper at 8a7d6b4^ (writes historical_refs.json)")
    ap.add_argument("--output-dir", required=True, type=Path,
                    help="where to write; paper/data holds the redrawn board's files (tools/export_paper_balanced.py)")
    args = ap.parse_args()
    x = args.experiments.resolve()
    out = args.output_dir.resolve()
    (out / "judges").mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "fields": ["corpus", "view", "k", "run_key", "parsed", "parse_status"],
                "judges": {}, "copied": {}}
    for name, rel in JUDGE_FILES.items():
        rows = export_judge(x / rel)
        dst = out / "judges" / f"{name}.json.gz"
        payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
        with gzip.GzipFile(dst, "wb", mtime=0) as fh:
            fh.write(payload)
        manifest["judges"][name] = {"source": rel, "source_sha256": sha256(x / rel), "rows": len(rows),
                                    "payload_sha256": hashlib.sha256(payload).hexdigest()}
        print(f"{name}: {len(rows)} rows")
    for dst_name, rel in COPIED.items():
        shutil.copyfile(x / rel, out / dst_name)
        manifest["copied"][dst_name] = {"source": rel, "sha256": sha256(out / dst_name)}
    c2_rows, manifest_shas, req_shas = export_c2_lengths(x)
    c2_dst = out / "c2_lengths.json"
    c2_payload = {"schema": 1, "fields": ["corpus", "run_key", "o200k_base", "chars"], "rows": c2_rows}
    c2_dst.write_text(json.dumps(c2_payload, separators=(",", ":")), encoding="utf-8")
    manifest["c2_lengths"] = {
        "file": "c2_lengths.json",
        "fields": c2_payload["fields"],
        "rows": len(c2_rows),
        "sha256": sha256(c2_dst),
        "sources": {slug: {"source": f"results/r3/manifest_controls_frontier_{slug}.jsonl",
                           "sha256": manifest_shas[slug]}
                    for slug in FRONTIER_SLUGS},
        "requests_sha256": hashlib.sha256(
            "\n".join(f"{sha}:{req_sha}" for sha, req_sha in sorted(req_shas.items())).encode("utf-8")
        ).hexdigest(),
    }
    print(f"c2_lengths: {len(c2_rows)} rows")
    refs = export_historical_refs(x, args.paper_snapshot.resolve())
    dst = out / "historical_refs.json"
    dst.write_text(json.dumps(refs, indent=1) + "\n", encoding="utf-8")
    manifest["historical_refs"] = {"file": dst.name, "sha256": sha256(dst), "sources": refs["sources"]}
    print("historical_refs: written")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
