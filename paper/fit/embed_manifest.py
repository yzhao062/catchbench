"""Every text the R5 reader embeds, one JSON row each, for an embedding run of your own.

    python -m paper.fit.embed_manifest --r5-texts-dir TEXTS --out manifest.jsonl     # TEXTS: paper.fit.texts output

Rows hold ``key``, ``corpus``, ``k``, ``run_key``, ``extra.pool`` (``board`` or ``outside``) and the text in
``extra.text``: the fitted text of every board run's ``full`` view (``paper.views.build``) and every outside-pool
text of ``paper.fit.texts``. ``key`` is the row identity the paper's vectors are keyed by: the SHA-256 of the
canonical JSON of the corpus, run key, k, view (``full``), model, revision, decoding (numbers as floats), and the
text's SHA-256. Embed each text with
``Qwen/Qwen3-Embedding-4B`` at revision ``5cf2132abc99cad020ac570b19d031efec650f2b``, no instruction prefix,
the end-of-text token appended, at most 32,768 tokens, last-token pooling, L2-normalized
(``paper.views.models.EMBED_DECODING``), and write one row ``{"key": ..., "extra": {"embedding": [...]}}`` per text.
``paper.fit.r5`` reads this manifest and that file. The paper's vectors were computed once on a GPU serving stack and
are not shipped (2 GB); another stack gives slightly different vectors and so slightly different R5 scores.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from paper.fit.boards import load_boards
from paper.fit.manifest import canonical_json, sha256_text
from paper.views.models import EMBED_DECODING, EMBED_MODEL_ID, EMBED_REVISION

DECODING = {k: v if isinstance(v, bool) or not isinstance(v, (int, float)) else float(v)
            for k, v in EMBED_DECODING.items()}


def rows(r5_texts_dir: Path):
    from paper.views.build import iter_requests

    for req in iter_requests(load_boards()):
        if req.view == "full":
            yield req.corpus, req.k, req.run_key, "board", req.text
    base = Path(r5_texts_dir)
    for line in open(base / "r5_texts_index.jsonl", encoding="utf-8"):
        e = json.loads(line)
        text = json.loads((base / "r5_texts" / e["sha256"][:2] / f"{e['sha256']}.json").read_text(encoding="utf-8"))["text"]
        if sha256_text(text) != e["sha256"]:
            raise ValueError(f"{e['run_key']}: stored text does not hash to its index entry")
        yield e["corpus"], e["k"], e["run_key"], "outside", text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r5-texts-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new path")
    tmp = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
    n = 0
    fh = open(tmp, "x", encoding="utf-8")
    try:
        with fh:
            for corpus, k, run_key, pool, text in rows(args.r5_texts_dir):
                identity = {"corpus": corpus, "run_key": run_key, "k": k, "view": "full", "model_id": EMBED_MODEL_ID,
                            "model_revision": EMBED_REVISION, "decoding": DECODING,
                            "request_sha256": sha256_text(text)}
                key = sha256_text(canonical_json(identity))
                fh.write(json.dumps({"key": key, "corpus": corpus, "k": k, "run_key": run_key,
                                     "extra": {"pool": pool, "text": text}}, ensure_ascii=False) + "\n")
                n += 1
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, args.out)
    print(f"wrote {n} rows to {args.out}")


if __name__ == "__main__":
    main()
