"""Reduce the E1 first-k LIVE results to the record that Table 2's two Early-warning rows read.

Table 2 prints, for each LIVE corpus, the spread of the entrants' within-fold ROC-AUC averaged over the
seven prefixes k = 4, 6, 8, 12, 16, 24, and 32 steps (the E1 definition, in which a reader sees only the
first k steps of a run). The entrants of that spread are the size curve + dependencies, the two
classifiers that read the full prefix vocabulary, and the six zero-shot judges. The per-prefix values
come from the six-judge R3 results, which ``python -m paper.replay --check`` regenerates from the shipped
answers as ``paper/golden/r3_six_judges.json``; ``data/firstk/e1_live.json`` keeps the per-prefix cells,
the run counts, and the digest of the file they were read from, and ``tools/emit_boards_table.py --firstk`` prints the rows from that record alone.

    python tools/firstk_e1_live.py <E1 results .json> [--out data/firstk/e1_live.json]

The input is that six-judge results file (``paper/golden/r3_six_judges.json``, a copy of the E1 impact
experiments' ``r3_results_<judges>.json``: per corpus, ``points[k].auc[reader].auc`` and ``points[k].n_runs``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ("4", "6", "8", "12", "16", "24", "32")
# the readers of the Table 2 spread, in the order the caption names them, and their printed names
FIELD = {"R-dep": "size curve + dependencies", "R2b": "TF-IDF classifier", "R5": "embedding classifier",
         "claudeopus55": "judge", "gpt62sol": "judge", "gemini4neon": "judge", "gptoss120b": "judge", "mistral2506": "judge",
         "qwen35_27b": "judge"}
CORPUS = {"swegym": "swegym", "taubench": "tau"}


def build(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {"schema": 1,
           "description": ("E1 LIVE early warning: within-fold ROC-AUC of each reader at k first steps, first-k folds. "
                           "Table 2 averages the seven prefixes of each reader and prints the spread of the field readers."),
           "source_file": path.name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "prefixes_k": [int(k) for k in PREFIXES], "field_readers": FIELD, "floor": 0.5, "corpora": {}}
    for name, key in CORPUS.items():
        points = raw[name]["points"]
        cells = {r: [points[k]["auc"][r]["auc"] for k in PREFIXES] for r in FIELD}
        out["corpora"][key] = {"n_runs_at_k4": int(points["4"]["n_runs"]), "n_failed_at_k4": int(points["4"]["n_failed"]),
                               "n_runs_by_k": {k: int(points[k]["n_runs"]) for k in PREFIXES}, "auc": cells}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "firstk" / "e1_live.json")
    args = parser.parse_args()
    record = build(args.results)
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
