"""Regenerate the eight fixed-prefix JSON files of the paper and compare them with the golden copies.

    python -m paper.replay --check          # exit 0 only if all eight files are identical, byte for byte
    python -m paper.replay --write DIR      # write the eight regenerated files to DIR and stop

The eight files, and the scripts they come from (the first seven vendored in this package):

    r3_six_judges.json     paper/run_r3.py   (r3/run_r3.py, six judges)
    m2_six_judges.json     paper/m2.py       (r3/m2.py, six judges)
    m3_readers.json        paper/m3_readers.py   (r3/m3_readers.py)
    extra_numbers_d.json   paper/extra_d.py  (item d of r3/extra_numbers.py, sliced for the figure source)
    a1b_results.json       paper/a1b.py      (r3/a1b_analyses.py)
    extra_numbers_a.json   paper/extra_a.py  (item a of r3/extra_numbers.py, sliced like item d)
    f1_results.json        paper/f1.py       (f1/run_f1.py)
    alert_reference.json   paper/alert_reference.py   (new in the release: the M2 rule on the finished trace,
                           and with cutoffs tried only at passed runs' scores)

Inputs: ``paper/data/`` (the saved answers of the six judges and the saved score tables), ``data/firstk/folds.json``
(the run table), and nothing else. No model call, no network, no corpus download, no corpus checkout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"

# The original wrote the R3, M2, and M3 files for the judges in this order (the order of the file names it gave them).
JUDGE_ORDER = ("gpt62sol", "claudeopus55", "gemini4neon", "gptoss120b", "mistral2506", "qwen35_27b")
OUTPUTS = ("r3_six_judges.json", "m2_six_judges.json", "m3_readers.json", "extra_numbers_d.json",
           "a1b_results.json", "extra_numbers_a.json", "f1_results.json", "alert_reference.json")


def regenerate(log=print) -> dict[str, str]:
    """Run the eight computations; return {file name: exact text}."""
    from . import a1b, alert_reference, extra_a, extra_d, f1, m2, m3_readers, run_r3

    t0 = time.time()
    out: dict[str, str] = {}

    r3 = run_r3.build({n: run_r3.JUDGES[n] for n in JUDGE_ORDER})
    out["r3_six_judges.json"] = json.dumps(run_r3.rnd(r3), indent=1) + "\n"
    log(f"r3_six_judges   {time.time() - t0:6.1f}s")

    m2_res = m2.build(list(JUDGE_ORDER))
    out["m2_six_judges.json"] = json.dumps(m2_res, indent=1) + "\n"
    log(f"m2_six_judges   {time.time() - t0:6.1f}s")

    # a1b and m3 tie their numbers to the R3 result (and m3 ties its C2/TF-IDF checks to a1b); the JSON
    # round trips give each the rounded values exactly as files would.
    r3_loaded = json.loads(out["r3_six_judges.json"])
    a1b_res = a1b.build(r3_loaded)
    out["a1b_results.json"] = json.dumps(a1b_res, indent=1) + "\n"
    log(f"a1b_results     {time.time() - t0:6.1f}s")

    m3 = m3_readers.build(r3_loaded, json.loads(out["a1b_results.json"]), JUDGE_ORDER)
    out["m3_readers.json"] = json.dumps(m3, indent=1) + "\n"
    log(f"m3_readers      {time.time() - t0:6.1f}s")

    ctx = extra_d.Ctx()
    d, cmp = extra_d.run_d(ctx, json.loads(out["m2_six_judges.json"]))
    if cmp["mismatches"]:
        raise SystemExit(f"item d disagrees with the M2 result: {cmp['mismatches'][:5]}")
    out["extra_numbers_d.json"] = json.dumps(extra_d.slice_d(d), indent=1) + "\n"
    log(f"extra_numbers_d {time.time() - t0:6.1f}s ({cmp['cells']} cells agree with M2)")

    ctx_a = extra_a.Ctx()
    a, cmp_a = extra_a.run_a(ctx_a, r3_loaded)
    if cmp_a["mismatches"]:
        raise SystemExit(f"item a disagrees with the R3 result: {cmp_a['mismatches'][:5]}")
    out["extra_numbers_a.json"] = json.dumps(extra_a.slice_a(a), indent=1) + "\n"
    log(f"extra_numbers_a {time.time() - t0:6.1f}s ({cmp_a['cells']} cells agree with R3)")

    f1_res = f1.build(
        r3_loaded,
        json.loads(out["m2_six_judges.json"]),
        json.loads(out["a1b_results.json"]),
        json.loads(out["extra_numbers_a.json"])["a"],
        json.loads(out["extra_numbers_d.json"])["d"],
    )
    out["f1_results.json"] = json.dumps(f1_res, indent=1) + "\n"
    log(f"f1_results      {time.time() - t0:6.1f}s")

    out["alert_reference.json"] = json.dumps(alert_reference.build(list(JUDGE_ORDER)), indent=1) + "\n"
    log(f"alert_reference {time.time() - t0:6.1f}s")
    return out


def first_difference(got: str, want: str) -> str:
    """The first differing JSON key path with both values, else the first differing line."""
    try:
        a, b = json.loads(got), json.loads(want)
    except ValueError:
        a = b = None
    if a is not None:
        found = _walk(a, b, "")
        if found:
            return found
    for i, (x, y) in enumerate(zip(got.splitlines(), want.splitlines()), 1):
        if x != y:
            return f"line {i}: regenerated {x!r} vs golden {y!r}"
    return f"lengths differ: regenerated {len(got)} bytes vs golden {len(want)} bytes"


def _walk(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            only_a, only_b = [k for k in a if k not in b], [k for k in b if k not in a]
            if only_a or only_b:
                return f"{path or '<root>'}: keys only in regenerated {only_a[:3]}, only in golden {only_b[:3]}"
            return f"{path or '<root>'}: key order differs"
        for k in a:
            r = _walk(a[k], b[k], f"{path}.{k}" if path else k)
            if r:
                return r
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: list length regenerated {len(a)} vs golden {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            r = _walk(x, y, f"{path}[{i}]")
            if r:
                return r
        return None
    if a != b or type(a) is not type(b):
        return f"{path}: regenerated {a!r} vs golden {b!r}"
    return None


def check(out: dict[str, str]) -> int:
    bad = 0
    for name in OUTPUTS:
        got = out[name].encode("utf-8")
        want = (GOLDEN / name).read_bytes()
        if got == want:
            print(f"OK       {name} ({len(got)} bytes identical)")
        else:
            bad += 1
            print(f"DIFFERS  {name}: {first_difference(out[name], want.decode('utf-8'))}")
    print("all eight files identical" if not bad else f"{bad} of {len(OUTPUTS)} files differ")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare the regenerated files with paper/golden/")
    ap.add_argument("--write", metavar="DIR", help="write the regenerated files to DIR")
    args = ap.parse_args(argv)
    if not (args.check or args.write):
        ap.error("give --check or --write DIR")
    out = regenerate()
    if args.write:
        d = Path(args.write)
        d.mkdir(parents=True, exist_ok=True)
        for name, text in out.items():
            with open(d / name, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        print(f"wrote {len(out)} files to {d}")
    return check(out) if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
