"""Which board entries run through the library, through which method, and with which adapter.

``ROWS`` names every migrated entry by its factory and row label. Two groups are discovered
from the committed caches rather than listed: the PRE judge rows (one per cache under
``data/pre/llm_judge_method``) and the 31 Who&When LLM-judge rows; ``CLASS_ROWS`` routes them by
class. ``KEPT`` names the entries that stay original. :func:`route` raises for an entry that is
in neither, so a row added to a factory needs a decision here before the board runs.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

# The Who&When protocol of an LLM-judge row -> the library method that runs it.
LLM_METHODS: Dict[str, str] = {
    "all_at_once": "step.llm_all_at_once",
    "step_by_step": "step.llm_step_by_step",
    "binary_search": "step.llm_binary_search",
}


@dataclass(frozen=True)
class Row:
    factory: str        # the board factory that yields the entry
    task_id: str        # the task whose tables show it
    label: str          # the board row label (the original object's ``method_id``)
    method_id: str      # the library method, or ``featurize.<statistic>`` for a run statistic
    adapter: str        # "<module>:<class>" in this subpackage

    def build(self, original: Any) -> Any:
        module, _, cls = self.adapter.partition(":")
        return getattr(importlib.import_module(f"{__package__}.{module}"), cls)(original, self.method_id)


def _rows(factory: str, task_id: str, adapter: str, pairs: Iterable[Tuple[str, str]]) -> List[Row]:
    return [Row(factory, task_id, label, method_id, adapter) for label, method_id in pairs]


ROWS: Tuple[Row, ...] = tuple(
    _rows("pre_methods", "pre_over_privilege", "config:RuleEntry", (
        ("flag_risky_perms", "config.flag_risky_perms"),
        ("owasp_excess_permissions", "config.owasp_excess_permissions"),
        ("owasp_excess_functionality", "config.owasp_excess_functionality"),
        ("owasp_privilege_escalation", "config.owasp_privilege_escalation"),
        ("unrequested_high_impact", "config.unrequested_high_impact"),
        ("sensitive_access", "config.sensitive_access"),
        ("owasp_asi_combined", "config.owasp_asi_combined"),
    ))
    + _rows("post_localization_methods", "post_localization", "rules:PostRandom", (("random", "step.random"),))
    + _rows("post_localization_methods", "post_localization", "rules:PostBlast",
            (("auditable (blast)", "step.blast"),))
    + _rows("post_localization_methods", "post_localization", "run_tabular:SeedLocalization",
            (("position", "step.position_supervised"), ("exec-rank (sup.)", "step.exec_rank")))
    + _rows("post_localization_methods", "post_localization", "graph:PyGODLocalization",
            (("pygod (graph AD)", "step.pygod_dominant_ww8"),))
    + _rows("post_detection_methods", "post_detection", "run_tabular:DetectionRandom", (("random", "run.random"),))
    + _rows("post_detection_methods", "post_detection", "run_tabular:DetectionLayer", (
        ("size (flat)", "run.lr_flat"), ("auditable (size+deps)", "run.lr_flatdep"), ("full", "run.lr_full")))
    + _rows("post_detection_methods", "post_detection", "run_tabular:DetectionPyOD",
            (("pyod-flatten (ECOD)", "run.pyod_ecod"),))
    + _rows("post_detection_methods", "post_detection", "graph:GraphADDetection",
            (("pygod (graph AD)", "run.pygod_dominant"), ("guardian (recon-AE)", "run.guardian_lite")))
    + _rows("post_detection_methods", "post_detection", "graph:GSafeguardDetection",
            (("g-safeguard (sup GNN)", "run.gsafeguard_lite"),))
    + _rows("pyod_extra_methods", "post_detection", "run_tabular:DetectionPyOD", (
        ("pyod-iforest", "run.pyod_iforest"), ("pyod-knn", "run.pyod_knn"), ("pyod-lof", "run.pyod_lof"),
        ("pyod-copod", "run.pyod_copod"), ("pyod-hbos", "run.pyod_hbos")))
    + _rows("pygod_extra_methods", "post_detection", "graph:GraphADDetection", (
        ("pygod-conad", "run.pygod_conad"), ("pygod-anomalydae", "run.pygod_anomalydae"),
        ("pygod-gaan", "run.pygod_gaan")))
    + _rows("gold_localization_methods", "gold_localization", "rules:GoldRandom", (("random", "step.random"),))
    + _rows("gold_localization_methods", "gold_localization", "rules:GoldRule", (
        ("position", "step.position_early_rule"), ("degree", "step.degree"),
        ("has-dep (control)", "step.has_dep"), ("max-span (control)", "step.max_span"),
        ("auditable (dep-anomaly)", "step.dep_anomaly")))
    + _rows("gold_localization_methods", "gold_localization", "graph:GoldPyGOD",
            (("pygod (graph AD)", "step.pygod_dominant_sg4"),))
    + _rows("gold_attribution_methods", "gold_attribution", "rules:AttribStat", (
        ("max-span (higher=stale)", "featurize.run_max_span"),
        ("edge-count (higher=stale)", "featurize.run_edge_count")))
    + _rows("live_streaming_methods", "live_streaming", "run_tabular:StreamingRandom", (("random", "run.random"),))
    + _rows("live_streaming_methods", "live_streaming", "run_tabular:StreamingLayer", (
        ("size (flat)", "run.lr_flat"), ("auditable (size+deps)", "run.lr_flatdep"), ("full", "run.lr_full")))
    + _rows("live_streaming_methods", "live_streaming", "run_tabular:StreamingPyOD",
            (("pyod (ECOD)", "run.pyod_ecod"),))
    + _rows("live_streaming_methods", "live_streaming", "online:StreamingOnline",
            (("dep-span (online)", "online.dep_span"),))
    + _rows("live_stale_methods", "live_stale_state", "online:StaleDetector", (
        ("random", "online.random"), ("dep-count (control)", "online.dep_count_z"),
        ("raw-span", "online.raw_span"), ("auditable (span z-score)", "online.span_z")))
)

# factory -> (original class name, task id, adapter): every object of that class is migrated.
CLASS_ROWS: Dict[str, Tuple[str, str, str]] = {
    "pre_methods": ("LlmJudgeNeededMethod", "pre_over_privilege", "config:JudgeEntry"),
    "discovered_llm_judge_methods": ("LLMJudgeLocalization", "post_localization", "llm:LLMJudge"),
}

# Entries that stay original: two PRE floors, the PRE oracle, and the attribution random floor.
KEPT: Tuple[Tuple[str, str], ...] = (
    ("pre_methods", "flag_all"),
    ("pre_methods", "flag_none"),
    ("pre_methods", "oracle_privilege_diff"),
    ("gold_attribution_methods", "random"),
)

_BY_LABEL = {(r.factory, r.label): r for r in ROWS}
if len(_BY_LABEL) != len(ROWS):
    raise RuntimeError("duplicate (factory, label) in ROWS")


def row_for(factory: str, original: Any) -> Optional[Row]:
    """The migrated row of ``original`` in ``factory``, or None for a kept entry."""
    label = original.method_id
    row = _BY_LABEL.get((factory, label))
    if row is not None:
        return row
    by_class = CLASS_ROWS.get(factory)
    if by_class is not None and type(original).__name__ == by_class[0]:
        method_id = "config.llm_needed" if factory == "pre_methods" else LLM_METHODS[original.method]
        return Row(factory, by_class[1], label, method_id, by_class[2])
    if (factory, label) in KEPT:
        return None
    raise LookupError(f"{factory}: board entry {label!r} is neither migrated (rows.ROWS) nor kept (rows.KEPT)")


def route(factory: str, originals: Iterable[Any]) -> List[Any]:
    """``originals`` in their order, each migrated entry replaced by its library-backed adapter."""
    out = []
    for original in originals:
        row = row_for(factory, original)
        out.append(original if row is None else row.build(original))
    return out
