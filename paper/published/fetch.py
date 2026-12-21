"""Fetch the pinned upstream inputs of the published-benchmark readings into ``$CATCHBENCH_UPSTREAM``.

    python -m paper.published.fetch            # default: paper/published/upstream (git-ignored)

R-Judge and agent-reward-bench are cloned and checked out at the commits below; the AgentRewardBench data and
judgments are downloaded at their dataset revision into ``agent-reward-bench-data``. AgentErrorBench needs no step
here: ``aeb.py`` downloads its three parquet files at the pinned revision into the Hugging Face cache.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("CATCHBENCH_UPSTREAM", HERE / "upstream"))

REPOS = {
    "R-Judge": ("https://github.com/Lordog/R-Judge", "83ce301da3ad50dd8b397e772863f5411c3d3dc2"),
    "agent-reward-bench": ("https://github.com/McGill-NLP/agent-reward-bench.git",
                           "05899fcfe52c925978944a23920373b7a9c63740"),
}
ARB_DATASET = ("McGill-NLP/agent-reward-bench", "b6d17e646009d6cb63d5dd7be78807b680693f61")


def clone(name: str, url: str, commit: str) -> None:
    target = UPSTREAM / name
    if not target.exists():
        subprocess.run(["git", "clone", url, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", commit], check=True)
    head = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise SystemExit(f"{name}: HEAD is {head}, expected {commit}")


def main() -> None:
    from huggingface_hub import snapshot_download

    UPSTREAM.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in REPOS.items():
        clone(name, url, commit)
    repo_id, revision = ARB_DATASET
    snapshot_download(repo_id, repo_type="dataset", revision=revision,
                      local_dir=str(UPSTREAM / "agent-reward-bench-data"),
                      allow_patterns=["data/**", "judgments/**"])
    print(f"upstream inputs in {UPSTREAM}")


if __name__ == "__main__":
    main()
