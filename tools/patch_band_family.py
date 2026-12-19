"""Replace the localization_band_top1 family of the statistical record with the merged-board family.

Reads the JSON written by tools/merge_judge_board.py and rewrites tools/statistical_tests_results.json
in place: the 28 band claims are swapped in the record's order, the family's claim ids follow, and no
other claim changes. Holm adjustment is within the family, as in tools/statistical_tests.py.

Usage:
    python tools/patch_band_family.py --merged <merged_board.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RECORD = ROOT / "tools" / "statistical_tests_results.json"
FAMILY = "localization_band_top1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged", required=True)
    args = parser.parse_args()
    merged = json.loads(pathlib.Path(args.merged).read_text())
    new_claims = merged["band_claims"]
    if len(new_claims) != 28:
        raise SystemExit(f"expected 28 band claims, got {len(new_claims)}")
    record = json.loads(RECORD.read_text())
    positions = [i for i, c in enumerate(record["claims"]) if c["family"] == FAMILY]
    if len(positions) != 28:
        raise SystemExit(f"record holds {len(positions)} band claims, expected 28")
    first = positions[0]
    if positions != list(range(first, first + 28)):
        raise SystemExit("band claims are not contiguous in the record")
    record["claims"][first:first + 28] = new_claims
    for fam in record["comparison_families"]:
        if fam["id"] == FAMILY:
            fam["claim_ids"] = [c["id"] for c in new_claims]
            fam["description"] = ("All 28 pairs among the top eight all-at-once judges of the "
                                  "sixteen-judge Who&When board.")
    RECORD.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"patched {FAMILY}: {new_claims[0]['label']} ... {new_claims[-1]['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
