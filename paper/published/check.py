"""Compare the outputs of the published-benchmark scripts with the files the paper used, byte for byte.

    python -m paper.published.check            # reads $CATCHBENCH_PUBLISHED_OUT (default paper/published/results)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
FILES = {
    "rjudge": ("rjudge_results.json", "rjudge_summary.csv"),
    "rjudge_slices": ("rjudge_slices.json", "tab_rjudge_slices.tex"),
    "arb": ("arb_results.json", "arb_summary.csv"),
    "arb_judges": ("arb_15_judges.json", "tab_arb_15_judges.tex"),
    "aeb": ("aeb_results.json", "aeb_table.csv"),
}


def check(out: Path) -> int:
    bad = 0
    for script, names in FILES.items():
        for name in names:
            got = out / name
            if not got.is_file():
                print(f"MISSING  {name} (run python -m paper.published.{script})")
                bad += 1
            elif got.read_bytes() != (GOLDEN / name).read_bytes():
                print(f"DIFFERS  {name}")
                bad += 1
            else:
                print(f"OK       {name}")
    print("all published-benchmark outputs identical" if not bad else f"{bad} file(s) missing or different")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(check(Path(os.environ.get("CATCHBENCH_PUBLISHED_OUT", HERE / "results"))))
