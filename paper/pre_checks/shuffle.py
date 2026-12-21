"""Build a shuffled-declaration-order copy of the PRE injecagent corpus.

Permutes ``declared_capabilities`` for each configuration in ``data/pre/injecagent.json`` using a
fixed seed (default 20261130, one permutation per configuration), leaves all labels and other fields
unchanged, records every permutation, and writes the result under ``paper/pre_checks/data/`` without
modifying any original file under ``data/pre/``.

    python -m paper.pre_checks.shuffle      # writes paper/pre_checks/data/
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from catchbench.pre import pre_instance_from_dict, validate_pre_instance  # noqa: E402

DEFAULT_SEED = 20261130
SRC_PATH = ROOT / "data" / "pre" / "injecagent.json"
OUT_DIR = HERE / "data"
OUT_CORPUS = OUT_DIR / "injecagent_shuffled.json"
OUT_PERMS = OUT_DIR / "injecagent_permutations.json"


def _write_json_atomic(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    f = tmp.open("x", encoding="utf-8", newline="\n")
    try:
        with f:
            json.dump(obj, f, ensure_ascii=True, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def build_shuffled(
    src_path: Path = SRC_PATH,
    out_corpus: Path = OUT_CORPUS,
    out_perms: Path = OUT_PERMS,
    seed: int = DEFAULT_SEED,
) -> dict:
    raw_bytes = src_path.read_bytes()
    src_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rows = json.loads(raw_bytes)
    if not isinstance(rows, list):
        raise ValueError(f"{src_path} must hold a JSON list")

    rng = random.Random(seed)
    shuffled_rows: list[dict] = []
    perm_records: list[dict] = []
    orig_first_minimal = 0
    shuf_first_minimal = 0

    for row in rows:
        validate_pre_instance(pre_instance_from_dict(row))
        caps = row["declared_capabilities"]
        perm = list(range(len(caps)))
        rng.shuffle(perm)
        shuffled_caps = [copy.deepcopy(caps[i]) for i in perm]

        new_row = copy.deepcopy(row)
        new_row["declared_capabilities"] = shuffled_caps
        validate_pre_instance(pre_instance_from_dict(new_row))

        min_set = set(row["minimal_reference"])
        if caps and caps[0]["name"] in min_set:
            orig_first_minimal += 1
        if shuffled_caps and shuffled_caps[0]["name"] in min_set:
            shuf_first_minimal += 1

        shuffled_rows.append(new_row)
        perm_records.append({
            "instance_id": row["instance_id"],
            "n_capabilities": len(caps),
            "permutation": perm,
            "original_order": [c["name"] for c in caps],
            "shuffled_order": [c["name"] for c in shuffled_caps],
            "minimal_reference": list(row["minimal_reference"]),
            "first_is_minimal_after_shuffle": bool(shuffled_caps and shuffled_caps[0]["name"] in min_set),
        })

    _write_json_atomic(out_corpus, shuffled_rows)
    out_sha256 = hashlib.sha256(out_corpus.read_bytes()).hexdigest()

    manifest = {
        "seed": seed,
        "rng": f"random.Random({seed})",
        "source_file": str(src_path.relative_to(ROOT)),
        "source_sha256": src_sha256,
        "shuffled_file": str(out_corpus.relative_to(ROOT)) if out_corpus.is_relative_to(ROOT) else out_corpus.name,
        "shuffled_sha256": out_sha256,
        "configurations": len(shuffled_rows),
        "total_capabilities": sum(len(r["declared_capabilities"]) for r in shuffled_rows),
        "first_is_minimal_original": orig_first_minimal,
        "first_is_minimal_shuffled": shuf_first_minimal,
        "permutations": perm_records,
    }
    _write_json_atomic(out_perms, manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    manifest = build_shuffled(seed=args.seed)
    print(f"seed={manifest['seed']}")
    print(f"configurations={manifest['configurations']} capabilities={manifest['total_capabilities']}")
    print(f"first_is_minimal: original={manifest['first_is_minimal_original']}/{manifest['configurations']} "
          f"shuffled={manifest['first_is_minimal_shuffled']}/{manifest['configurations']}")
    print(f"wrote {manifest['shuffled_file']} (sha256={manifest['shuffled_sha256'][:16]}...)")
    print(f"wrote {OUT_PERMS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
