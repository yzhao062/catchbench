"""The board's consumption gate: the migrated entries are computed by auditable, and only they.

``catchbench.via_auditable`` routes 79 board entries through the library. Numerical equality
with the pre-migration board cannot show that the library is what the board reads, because the
retained original implementations produce the same numbers. Two checks on the production CLI
(``catchbench.cli.main``, no factory rewired) do:

1. Sentinels. Every original scoring core a migrated entry replaced (``SENTINELS``) is swapped
   for a function that records the call and raises. The board must complete with no call
   recorded.
2. Perturbation. ``catchbench.via_auditable._build.consume`` is replaced by ``Perturbed``, which
   alters every library output the board reads: seeded noise on scores, a shifted step for
   single-step predictions, flipped flags and emptied excess sets for configuration findings.
   Every migrated entry must change in every board section of its task where it appears, each
   derived row (``DERIVED_ROWS``) must change with its entry, and no other row may change.

Usage::

    python tools/board_consumption.py board --out board.txt               # sentinels on
    python tools/board_consumption.py board --perturbed --out perturbed.txt
    python tools/board_consumption.py check board.txt perturbed.txt [--before BOARD] [--report R]
    python tools/board_consumption.py all --out-dir DIR [--before BOARD]

``board`` scores one board in-process and exits 1 if a sentinel was called; its output is the
board ``run.py`` prints, so ``board.yml`` checks it against the golden as well. ``check`` compares
the two boards and pins the replay of the LLM-judge caches: the library's prompt hashes and the
all-at-once prompt of the first Who&When run (``12cff8a0af5b``, the hash the 11 all-at-once
caches carry); with ``--before`` the first board must also equal ``BOARD`` byte for byte. ``all``
runs both boards in child processes and then the check, writing ``board.txt``,
``board-perturbed.txt`` and ``consumption.json`` to ``DIR``. Every command needs the full
dependencies and the corpora, as the board does. The tests (``tests/test_via_auditable*.py``)
import the same lists, proxy and comparison and apply them to synthetic tasks.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]

# The board factories in the order ``cli.main`` first calls them.
FACTORIES: Tuple[Tuple[str, str], ...] = (
    ("catchbench.pre", "pre_methods"),
    ("catchbench.post", "post_localization_methods"),
    ("catchbench.llm_judge", "discovered_llm_judge_methods"),
    ("catchbench.detection", "post_detection_methods"),
    ("catchbench.pyod_extra", "pyod_extra_methods"),
    ("catchbench.pygod_extra", "pygod_extra_methods"),
    ("catchbench.gold", "gold_localization_methods"),
    ("catchbench.gold", "gold_attribution_methods"),
    ("catchbench.live", "live_streaming_methods"),
    ("catchbench.live", "live_stale_methods"),
)

# Original scoring cores that no board entry may call, as "module:attr" or "module:Class.attr".
# A sentinel replaces that one binding, so GRADE's own modules keep the function objects their
# task construction calls: task construction may use the original feature code, scoring may not.
SENTINELS: Tuple[str, ...] = (
    # PRE
    "catchbench.pre_static_scanner:_RuleScanner.evaluate",
    "catchbench.pre_static_scanner:rule_excess_permissions",
    "catchbench.pre_static_scanner:rule_excess_functionality",
    "catchbench.pre_static_scanner:rule_privilege_escalation",
    "catchbench.pre_static_scanner:rule_unrequested_high_impact",
    "catchbench.pre_static_scanner:rule_sensitive_access",
    "catchbench.pre_static_scanner:rule_owasp_asi",
    "catchbench.pre_baselines:FlagRiskyPermsMethod.evaluate",
    "catchbench.pre_baselines:LlmJudgeNeededMethod.evaluate",
    # POST localization
    "catchbench.post:_seed_metrics",
    "catchbench.post:_SeedModel.evaluate",
    "catchbench.post:_auditable_blast",
    "catchbench.post:AuditableBlast.evaluate",
    "catchbench.post:_step_matrix",
    "catchbench.post:PyGODLocalization.evaluate",
    "catchbench.llm_judge:_score_vector",
    "catchbench.llm_judge:LLMJudgeLocalization.evaluate",
    # POST detection
    "catchbench.detection:_cv",
    "catchbench.detection:RandomDetection.evaluate",
    "catchbench.detection:PyODFlatten.evaluate",
    "catchbench.detection:PyGODDetection.evaluate",
    "catchbench.detection:GuardianDetection.evaluate",
    "catchbench.detection:GSafeguardDetection.evaluate",
    "catchbench.pyod_extra:IForestDetection.evaluate",
    "catchbench.pyod_extra:KNNDetection.evaluate",
    "catchbench.pyod_extra:LOFDetection.evaluate",
    "catchbench.pyod_extra:COPODDetection.evaluate",
    "catchbench.pyod_extra:HBOSDetection.evaluate",
    "catchbench.pygod_extra:_pygod_extra_node_scores",
    "catchbench.pygod_extra:_PyGODExtraDetection.evaluate",
    "catchbench.graph_ad:pygod_node_scores",
    "catchbench.graph_ad:nx_to_graph",
    "catchbench.agent_detectors:guardian_run_scores",
    "catchbench.agent_detectors:gsafeguard_cv_auc",
    # Gold
    "catchbench.gold:_degrees",
    "catchbench.gold:_zmax",
    "catchbench.gold:_ScoreMethod.scores",
    "catchbench.gold:_ScoreMethod.evaluate",
    "catchbench.gold:GoldRandom.scores",
    "catchbench.gold:GoldRandom.evaluate",
    "catchbench.gold:pygod_node_scores",
    "catchbench.gold:GoldPyGOD.scores",
    "catchbench.gold:GoldPyGOD.evaluate",
    "catchbench.gold:_AttribScore.evaluate",
    # LIVE
    "catchbench.live:_cv",
    "catchbench.live:RandomLive.auc_curve",
    "catchbench.live:RandomLive.evaluate",
    "catchbench.live:_PrefixECOD.auc_curve",
    "catchbench.live:_PrefixECOD.evaluate",
    "catchbench.live:_span_series",
    "catchbench.live:_count_series",
    "catchbench.live:_online_z",
    "catchbench.live:_mean_span",
    "catchbench.live:RandomOnline._det",
)

# task_id -> board section headers (prefixes) where that task's entries appear.
SECTIONS: Dict[str, Tuple[str, ...]] = {
    "pre_over_privilege": ("[PRE] pre_over_privilege :: multi", "[PRE] pre_over_privilege :: F1 by source"),
    "post_localization": ("[POST] post_localization ::",),
    "post_detection": ("[POST] post_detection ::",),
    "gold_localization": ("[POST] gold_localization ::", "Gold per-fault breakdown",
                          "Gold eligibility-matched control", "Gold seed robustness"),
    "gold_attribution": ("[POST] gold_attribution ::", "Gold attribution seed robustness"),
    "live_streaming": ("[LIVE] live_streaming ::", "LIVE streaming early-warning"),
    "live_stale_state": ("[LIVE] live_stale_state ::", "LIVE stale-state online detection",
                         "LIVE stale-state seed robustness"),
}

# Report lines without a row label of their own, computed from a migrated entry's scores:
# (section header prefix, line prefix, (task_id, label) of the entry they derive from).
DERIVED_ROWS: Tuple[Tuple[str, str, Tuple[str, str]], ...] = (
    ("Gold seed robustness", "matched stale max-span", ("gold_localization", "max-span (control)")),
)

# The library's prompt hashes (``llm_judge._protocol_prompt_sha``) and the md5[:12] of the
# all-at-once prompt of the first Who&When run, which the all-at-once caches carry.
PROMPT_SHAS = {"all_at_once": "35fe2d42f55b", "step_by_step": "e4e35c9bd9e3", "binary_search": "292b9b0a0d4c"}
FIRST_RUN_PROMPT_SHA = "12cff8a0af5b"


# --- the perturbation proxy -----------------------------------------------------------------------

_SCORE_ENTRIES = ("decision_function", "fit_score", "step_scores", "step_alarm_scores")
_BATCH_ENTRIES = ("step_scores_batch", "fit_step_scores")


def _noisy(rng, out):
    import numpy as np

    arr = np.asarray(out, dtype=float)
    scale = float(arr.std()) + 1.0 if arr.size else 1.0
    return arr + rng.standard_normal(arr.shape) * scale


def _flip(finding):
    from dataclasses import replace

    flag, excess = finding.flag, finding.excess
    return replace(finding, flag=None if flag is None else not flag, excess=type(excess)() if excess else excess)


class Perturbed:
    """A pass-through proxy that alters the scoring outputs of ``inner``. Noise (rather than
    negation) also moves zero-signal controls, whose rows a monotone transform can leave as they
    were."""

    def __init__(self, inner: Any, seed: int = 20261019) -> None:
        import numpy as np

        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_rng", np.random.RandomState(seed))

    def __getattr__(self, name: str):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr
        rng = self._rng
        if name in _SCORE_ENTRIES:
            return lambda *a, **k: _noisy(rng, attr(*a, **k))
        if name in _BATCH_ENTRIES:
            return lambda *a, **k: [_noisy(rng, v) for v in attr(*a, **k)]
        if name == "prefix_score":
            return lambda *a, **k: float(attr(*a, **k)) + float(rng.standard_normal()) + 1.0
        if name == "predict_step":
            def shifted(trace, *a, **k):
                top = attr(trace, *a, **k)
                return 0 if top is None else top + 1
            return shifted
        if name == "predict":
            def moved(trace, *a, **k):
                p = dict(attr(trace, *a, **k))
                p["top"] = 0 if p.get("top") is None else p["top"] + 1
                p["ranking"] = list(reversed(p.get("ranking") or []))
                return p
            return moved
        if name in ("audit", "audit_many"):
            def flipped(*a, **k):
                res = attr(*a, **k)
                return [_flip(f) for f in res] if isinstance(res, list) else _flip(res)
            return flipped
        if name == "fit":
            def fit(*a, **k):
                attr(*a, **k)
                return self
            return fit
        return attr

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)


# --- sentinels ------------------------------------------------------------------------------------

class SentinelError(RuntimeError):
    pass


def resolve(spec: str) -> Tuple[Any, str]:
    mod, _, attr = spec.partition(":")
    owner = importlib.import_module(mod)
    for part in attr.split(".")[:-1]:
        owner = getattr(owner, part)
    return owner, attr.split(".")[-1]


def install_sentinels(setter: Callable[[Any, str, Any], None], hits: List[str]) -> None:
    """Replace every ``SENTINELS`` binding through ``setter(owner, name, value)`` (``setattr``, or
    pytest's ``monkeypatch.setattr``) with a function that appends its spec to ``hits`` and raises.
    Hits are recorded as well as raised, because a caller may swallow the exception."""
    for spec in SENTINELS:
        owner, name = resolve(spec)
        if not hasattr(owner, name):
            raise RuntimeError(f"sentinel {spec} names nothing")

        def raiser(*args, _spec=spec, **kwargs):
            hits.append(_spec)
            raise SentinelError(f"original scoring core {_spec} was called by the board")

        setter(owner, name, raiser)


def install_perturbation(setter: Callable[[Any, str, Any], None]) -> None:
    from catchbench.via_auditable import _build

    setter(_build, "consume", Perturbed)


# --- the migrated entries -------------------------------------------------------------------------

def migrated_entries() -> List[Tuple[str, str]]:
    """``(task_id, row label)`` of every entry the production factories route through the library."""
    from catchbench.via_auditable import _build
    from catchbench.via_auditable.rows import row_for

    out = []
    for module, name in FACTORIES:
        for obj in getattr(importlib.import_module(module), name)():
            if isinstance(obj, _build.Entry):
                out.append((row_for(name, obj.original).task_id, obj.method_id))
    return out


# --- comparing two boards ---------------------------------------------------------------------------

Section = Tuple[str, List[str]]
_VALUE = re.compile(r"\s+[-+>.]?\d")


def parse_board(text: str) -> List[Section]:
    sections: List[Section] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("  "):
            if sections:
                sections[-1][1].append(line)
        else:
            sections.append((line, []))
    return sections


def _label(row: str) -> str:
    """The row's text up to its first value (the whole row when it has none)."""
    s = row.strip()
    m = _VALUE.search(s)
    return s[:m.start()] if m else s


def _row(rows: List[str], label: str) -> Optional[str]:
    """The row whose label is exactly ``label``: the label is followed by the end of the line or
    by its first value, so "random" does not match "random (matched)"."""
    for r in rows:
        s = r.strip()
        if s.startswith(label) and (len(s) == len(label) or _VALUE.match(s[len(label):])):
            return r
    return None


def compare(board: str, perturbed: str, entries: List[Tuple[str, str]],
            derived: Tuple[Tuple[str, str, Tuple[str, str]], ...] = DERIVED_ROWS) -> dict:
    """Every entry changes in every section of its task where it appears (and is in a main
    table), each derived row changes, and nothing else changes. The two boards must have the same
    sections and rows in the same order, so a row that disappears fails instead of counting as a
    change."""
    lib, per = parse_board(board), parse_board(perturbed)
    if [h for h, _ in lib] != [h for h, _ in per]:
        return {"passed": False, "error": "the two boards have different section headers"}
    for (h, rows_l), (_, rows_p) in zip(lib, per):
        if [_label(r) for r in rows_l] != [_label(r) for r in rows_p]:
            return {"passed": False, "error": f"the two boards have different rows in section {h!r}"}
    results, failed = {}, 0
    for task_id, label in entries:
        prefixes = SECTIONS[task_id]
        seen, unchanged_in = 0, []
        for (h, rows_l), (_, rows_p) in zip(lib, per):
            if not any(h.startswith(p) for p in prefixes):
                continue
            a, b = _row(rows_l, label), _row(rows_p, label)
            if a is None:
                continue
            seen += 1
            if a == b:
                unchanged_in.append(h)
        main = any(h.startswith("[") and _row(r, label) is not None
                   for h, r in lib if any(h.startswith(p) for p in prefixes))
        ok = main and seen > 0 and not unchanged_in
        failed += not ok
        results[f"{task_id} | {label}"] = {"sections": seen, "unchanged_in": unchanged_in,
                                           "in_main_table": main, "passed": ok}
    for section, line, source in derived:
        pairs = [(a, b) for (h, rows_l), (_, rows_p) in zip(lib, per) if h.startswith(section)
                 for a, b in zip(rows_l, rows_p) if _row([a], line) is not None]
        ok = bool(pairs) and all(a != b for a, b in pairs)
        failed += not ok
        results[f"derived | {section} | {line}"] = {"sections": len(pairs), "passed": ok,
                                                    "source": " | ".join(source)}
    labels: Dict[str, List[str]] = {}
    for task_id, label in entries:
        labels.setdefault(label, []).extend(SECTIONS[task_id])
    unexpected = []
    for (h, rows_l), (_, rows_p) in zip(lib, per):
        for a, b in zip(rows_l, rows_p):
            if a == b:
                continue
            from_derived = any(h.startswith(sec) and _row([a], line) is not None for sec, line, _ in derived)
            owned = any(any(h.startswith(p) for p in prefixes) and _row([a], label) is not None
                        for label, prefixes in labels.items())
            if not from_derived and not owned:
                unexpected.append(f"{h} :: {a.strip()[:60]}")
    return {"passed": failed == 0 and not unexpected, "entries": results, "failed_entries": failed,
            "unexpected_changes": unexpected}


# --- the LLM-judge replay pins -----------------------------------------------------------------------

def prompt_pins() -> dict:
    from auditable.llm.who_when import all_at_once_prompt
    from catchbench.llm_judge import _protocol_prompt_sha, load_judge_runs

    shas = {m: _protocol_prompt_sha(m) for m in PROMPT_SHAS}
    first = hashlib.md5(all_at_once_prompt(load_judge_runs()[0]).encode("utf-8")).hexdigest()[:12]
    return {"prompt_shas": shas, "first_run_prompt_sha": first,
            "passed": shas == PROMPT_SHAS and first == FIRST_RUN_PROMPT_SHA}


# --- running the boards -------------------------------------------------------------------------------

def score_board(out: str, perturbed: bool = False) -> List[str]:
    """One board run in this process with the sentinels on (and the library outputs perturbed when
    asked), written to ``out``; returns the sentinel hits."""
    hits: List[str] = []
    install_sentinels(setattr, hits)
    if perturbed:
        install_perturbation(setattr)
    from catchbench import cli

    argv, sys.argv = sys.argv, ["catchbench"]
    try:
        with open(out, "w", encoding="utf-8", newline="\n") as fh, contextlib.redirect_stdout(fh):
            cli.main()
    finally:
        sys.argv = argv
    return hits


def check(board: Path, perturbed: Path, before: Optional[Path] = None) -> Dict[str, Any]:
    """The comparison of the two boards, the prompt pins and, with ``before``, the byte equality."""
    entries = migrated_entries()
    report: Dict[str, Any] = {"migrated_entries": len(entries),
                              "consumption": compare(board.read_text(encoding="utf-8"),
                                                     perturbed.read_text(encoding="utf-8"), entries),
                              "prompt_pins": prompt_pins()}
    passed = report["consumption"]["passed"] and report["prompt_pins"]["passed"]
    if before is not None:
        report["equals_before"] = board.read_bytes() == before.read_bytes()
        passed = passed and report["equals_before"]
    report["passed"] = passed
    return report


def _summary(report: Dict[str, Any]) -> str:
    failed = [k for k, v in report.get("consumption", {}).get("entries", {}).items() if not v["passed"]]
    unexpected = report.get("consumption", {}).get("unexpected_changes", [])
    return (f"board consumption: {'PASS' if report['passed'] else 'FAIL'} "
            f"({report.get('migrated_entries')} migrated entries)"
            + (f"; failed: {failed}" if failed else "") + (f"; unexpected changes: {unexpected}" if unexpected else "")
            + ("" if report.get("prompt_pins", {}).get("passed", True) else f"; prompt pins: {report['prompt_pins']}")
            + ("" if report.get("equals_before", True) else "; the board differs from --before"))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_board = sub.add_parser("board", help="score one board with the sentinels on")
    p_board.add_argument("--out", required=True)
    p_board.add_argument("--perturbed", action="store_true", help="also perturb the library outputs")
    p_check = sub.add_parser("check", help="compare a sentinel board with a perturbed board")
    p_check.add_argument("board")
    p_check.add_argument("perturbed")
    p_check.add_argument("--before", help="a board the first board must equal byte for byte")
    p_check.add_argument("--report", help="write the JSON report here")
    p_all = sub.add_parser("all", help="both boards in child processes, then the check")
    p_all.add_argument("--out-dir", required=True)
    p_all.add_argument("--before", help="a board the sentinel board must equal byte for byte")
    args = parser.parse_args(argv)

    if args.command == "board":
        hits = score_board(args.out, args.perturbed)
        if hits:
            print(f"original scoring cores were called: {sorted(set(hits))}", file=sys.stderr)
        return 1 if hits else 0
    if args.command == "check":
        report = check(Path(args.board), Path(args.perturbed), Path(args.before) if args.before else None)
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(_summary(report))
        return 0 if report["passed"] else 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    board, perturbed = out_dir / "board.txt", out_dir / "board-perturbed.txt"
    script = str(Path(__file__).resolve())
    for out, flags in ((board, []), (perturbed, ["--perturbed"])):
        code = subprocess.call([sys.executable, script, "board", "--out", str(out)] + flags, env=dict(os.environ))
        if code:
            print(f"board consumption: FAIL (the board for {out.name} exited {code})")
            return 1
    report = check(board, perturbed, Path(args.before) if args.before else None)
    (out_dir / "consumption.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(_summary(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
