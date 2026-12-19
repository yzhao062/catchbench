"""``catchbench.via_auditable``: the board entries computed through the auditable library.

The production factories are called as they are, with no rewiring; synthetic tasks
(``_via_auditable_tasks``) stand in for the corpora, so nothing is downloaded. For every migrated
entry whose library method needs neither PyOD nor torch, two consumption checks hold: with the
original scoring cores replaced by raising sentinels the entry still scores, and with the library
outputs perturbed (``_build.consume``) everything the board's tables read from it changes. The PyOD
and torch entries get the same checks in ``test_via_auditable_graph_ad.py`` (the graph-ad job), and
``tools/board_consumption.py`` runs both checks on the full board.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import _via_auditable_tasks as tasks
import board_consumption as bc
from catchbench.via_auditable import _build, rows

# Library methods that import PyOD or torch; their entries are tested in the graph-ad job.
HEAVY = {"run.pyod_ecod", "run.pyod_iforest", "run.pyod_knn", "run.pyod_lof", "run.pyod_copod", "run.pyod_hbos",
         "step.pygod_dominant_ww8", "step.pygod_dominant_sg4", "run.pygod_dominant", "run.pygod_conad",
         "run.pygod_anomalydae", "run.pygod_gaan", "run.guardian_lite", "run.gsafeguard_lite"}
FACTORY_MODULES = dict((name, module) for module, name in bc.FACTORIES)
CORE_ROWS = [r for r in rows.ROWS if r.method_id not in HEAVY and r.task_id != "pre_over_privilege"]
PRE_ROWS = [r for r in rows.ROWS if r.task_id == "pre_over_privilege"]


@pytest.fixture
def sentinels(monkeypatch):
    hits: list = []
    bc.install_sentinels(monkeypatch.setattr, hits)
    yield hits
    assert not hits, f"original scoring cores were called: {sorted(set(hits))}"


def _flat(values):
    """Every number in a nested structure of dicts, lists and arrays, in a fixed order."""
    if isinstance(values, dict):
        return [x for k in sorted(values, key=str) for x in _flat(values[k])]
    if isinstance(values, (list, tuple, np.ndarray)):
        return [x for v in values for x in _flat(v)]
    return [float(values)]


def _consumed(monkeypatch, score):
    """``score()``, the outputs the board's tables read keyed by entry point, before and after the
    library outputs are perturbed. Every entry point must change on its own, so one that stops
    reading the library fails even when another still does, and a value finite before stays
    finite."""
    plain = {k: _flat(v) for k, v in score().items()}
    monkeypatch.setattr(_build, "consume", bc.Perturbed)
    perturbed = {k: _flat(v) for k, v in score().items()}
    assert plain and plain.keys() == perturbed.keys()
    for name in plain:
        a, b = plain[name], perturbed[name]
        assert a and len(a) == len(b), name
        assert not any(math.isnan(v) for v in a), name
        assert all(math.isfinite(q) for p, q in zip(a, b) if math.isfinite(p)), f"{name} became non-finite"
        assert a != b, f"perturbing the library outputs left {name} unchanged"


# --- routing --------------------------------------------------------------------------------------

def test_every_factory_entry_is_migrated_or_kept():
    import importlib

    migrated, kept = [], []
    for module, name in bc.FACTORIES:
        if name == "discovered_llm_judge_methods":
            continue  # its cache check needs the Who&When corpus; tested on a synthetic corpus below
        for obj in getattr(importlib.import_module(module), name)():
            (migrated if isinstance(obj, _build.Entry) else kept).append((name, obj.method_id))
    static = {(r.factory, r.label) for r in rows.ROWS}
    assert static <= set(migrated)
    judge = [m for m in migrated if m not in static]
    assert judge and all(f == "pre_methods" and label.startswith("llm_judge_needed") for f, label in judge)
    assert kept == list(rows.KEPT)


def test_the_llm_factory_routes_every_judge_row():
    from catchbench.llm_judge import LLMJudgeLocalization

    originals = [LLMJudgeLocalization(m, "some-model") for m in rows.LLM_METHODS]
    routed = rows.route("discovered_llm_judge_methods", originals)
    assert [type(e).__name__ for e in routed] == ["LLMJudge"] * 3
    assert [e.library_method for e in routed] == list(rows.LLM_METHODS.values())
    assert [e.original for e in routed] == originals
    assert [e.method_id for e in routed] == [o.method_id for o in originals]


def test_an_entry_with_no_routing_decision_raises():
    from types import SimpleNamespace

    new = SimpleNamespace(method_id="a new baseline", supports={"post_detection"})
    with pytest.raises(LookupError, match="neither migrated"):
        rows.route("post_detection_methods", [new])


def test_rows_name_library_methods_statistics_and_adapters():
    import importlib

    from auditable import featurize
    from auditable.methods import get_method

    for r in rows.ROWS:
        if r.method_id.startswith("featurize."):
            assert callable(getattr(featurize, r.method_id.split(".", 1)[1]))
        else:
            assert get_method(r.method_id).card.method_id == r.method_id
        module, _, cls = r.adapter.partition(":")
        assert isinstance(getattr(importlib.import_module(f"catchbench.via_auditable.{module}"), cls), type)
        assert r.task_id in bc.SECTIONS and r.factory in FACTORY_MODULES
    assert set(rows.LLM_METHODS.values()) <= {m.method_id for m in __import__("auditable").list_methods()}


def test_the_subpackage_refuses_an_older_auditable(monkeypatch):
    import auditable

    import catchbench.via_auditable as va

    assert va._release("0.3.0") == (0, 3, 0) and va._release("0.3.1rc1") == (0, 3, 1)
    assert va._release("1.0") == (1, 0)
    monkeypatch.setattr(auditable, "__version__", "0.2.1")
    with pytest.raises(ImportError, match=r"auditable>=0\.3\.0.*0\.2\.1"):
        va._check_auditable()


# --- consumption, entry by entry ------------------------------------------------------------------

@pytest.mark.parametrize("row", CORE_ROWS, ids=lambda r: f"{r.task_id}-{r.method_id}")
def test_a_core_entry_scores_without_its_original_core_and_reads_the_library(row, sentinels, monkeypatch):
    task = tasks.BUILDERS[row.task_id]()
    module = FACTORY_MODULES[row.factory]
    _consumed(monkeypatch, lambda: tasks.outputs(tasks.entry(module, row.factory, row.label), task))


def test_the_consumption_check_fails_when_one_entry_point_stops_reading_the_library(sentinels, monkeypatch):
    from catchbench.via_auditable import rules as adapters

    row = next(r for r in rows.ROWS if r.adapter == "rules:GoldRule")
    task = tasks.gold()
    # scores() still reads the library; only evaluate() is cut off from it
    monkeypatch.setattr(adapters.GoldRule, "evaluate", lambda self, t: {"top1": 0.0, "top3": 0.0, "mrr": 0.0})
    with pytest.raises(AssertionError, match="left evaluate unchanged"):
        _consumed(monkeypatch, lambda: tasks.outputs(tasks.entry("catchbench.gold", row.factory, row.label), task))


@pytest.fixture(scope="module")
def pre_task():
    from catchbench.pre import PreOverPrivilege

    task = PreOverPrivilege()
    task.setup()
    return task


@pytest.mark.parametrize("row", PRE_ROWS, ids=lambda r: r.method_id)
def test_a_pre_rule_entry_scores_without_its_original_rule_and_reads_the_library(row, pre_task, sentinels,
                                                                                    monkeypatch):
    _consumed(monkeypatch, lambda: {"evaluate": tasks.entry("catchbench.pre", "pre_methods", row.label)
                                    .evaluate(pre_task)})


def test_the_pre_judge_entry_replays_its_cache_through_the_library(pre_task, sentinels, monkeypatch):
    from catchbench.pre import pre_methods

    judges = [m for m in pre_methods() if getattr(m, "library_method", None) == "config.llm_needed"]
    assert judges
    label = judges[0].method_id
    _consumed(monkeypatch, lambda: {"evaluate": tasks.entry("catchbench.pre", "pre_methods", label).evaluate(pre_task)})


# --- the LLM-judge replay -------------------------------------------------------------------------

def _recorded_run(method, view_run, target):
    """The record the cache would hold for one run whose judge names ``target``, written by the
    library's own driver against a scripted backend."""
    from auditable.llm import FixedResponseBackend
    from auditable.methods import get_method

    n = len(view_run["steps"])
    if method == "all_at_once":
        others = [i for i in range(n) if i != target]
        replies = [f"MISTAKE_STEP: {target}\nRANKING: " + ", ".join(map(str, [target] + others[:2]))]
    elif method == "step_by_step":
        replies = ["VERDICT: NO"] * target + [f"VERDICT: {target}"]
    else:
        replies, lo, hi = [], 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            second = target > mid
            replies.append(f"VERDICT: {'SECOND' if second else 'FIRST'}")
            lo, hi = (mid + 1, hi) if second else (lo, mid)
    judge = get_method(rows.LLM_METHODS[method])(backend=FixedResponseBackend(replies), model="synthetic")
    return dict(judge.predict(view_run))


@pytest.fixture
def judge_corpus(monkeypatch):
    """A synthetic Who&When corpus and one cache per protocol, swapped in for the committed ones.
    The judge names the decisive step on two runs in three, and a later step otherwise."""
    import catchbench.llm_judge as lj
    from catchbench.via_auditable import views

    task = tasks.localization(seed=1)
    view = views.localization_view(task, texts=True)
    judge_runs = [{"key": f"run-{i}", "steps": r["steps"], "mistake": r["mistake"]} for i, r in enumerate(task.runs)]
    caches = {}
    for method in rows.LLM_METHODS:
        preds = {}
        for i, (r, vr) in enumerate(zip(task.runs, view.runs)):
            target = r["mistake"] if i % 3 else min(r["mistake"] + 1, len(r["steps"]) - 1)
            preds[f"run-{i}"] = _recorded_run(method, vr, target)
        caches[method] = {"predictions": preds}
    monkeypatch.setattr(lj, "load_judge_runs", lambda: judge_runs)
    monkeypatch.setattr(lj, "load_cache", lambda method, model: caches.get(method))
    return task, caches


def _judge(method):
    """The first entry of protocol ``method`` that the production factory discovers. The synthetic
    caches stand in for every committed model, so all 33 committed caches are discovered."""
    from catchbench.llm_judge import discovered_llm_judge_methods

    return next(e for e in discovered_llm_judge_methods() if e.method == method)


def test_the_llm_factory_routes_every_discovered_judge_through_the_library(judge_corpus):
    import glob
    import os

    import catchbench.llm_judge as lj

    expected = []
    for path in sorted(glob.glob(os.path.join(lj._CACHE_DIR, "whoandwhen__*__*.json"))):
        parts = os.path.basename(path)[:-len(".json")].split("__")
        if len(parts) == 3 and parts[1] in rows.LLM_METHODS:
            expected.append((parts[1], parts[2]))
    entries = lj.discovered_llm_judge_methods()
    assert len(expected) == 33
    assert [(e.method, e.model) for e in entries] == expected
    assert [e.method_id for e in entries] == [f"llm-judge {m.replace('_', '-')} ({model})" for m, model in expected]
    assert all(type(e).__name__ == "LLMJudge" and e.library_method == rows.LLM_METHODS[e.method] for e in entries)


@pytest.mark.parametrize("method", list(rows.LLM_METHODS))
def test_an_llm_judge_entry_replays_its_cache_through_the_library(method, judge_corpus, sentinels, monkeypatch):
    task, _ = judge_corpus
    _consumed(monkeypatch, lambda: {"evaluate": _judge(method).evaluate(task)})


@pytest.mark.parametrize("method, refusal", [
    ("all_at_once", "run 4: the library replay gives top"),
    ("binary_search", "run 4: the library replay gives step"),
    # the replay ends on the recorded step, so a step past the logged prefixes is refused before it runs
    ("step_by_step", "not a consecutive prefix sequence ending at the named step"),
])
def test_a_cache_whose_step_disagrees_with_its_reply_or_log_raises(method, refusal, judge_corpus):
    task, caches = judge_corpus
    rec = caches[method]["predictions"]["run-4"]
    rec["top"] = len(task.runs[4]["steps"]) - 1 if rec["top"] == 0 else 0
    if method == "step_by_step":
        rec["top"] = len(task.runs[4]["steps"]) - 1
        rec["raw"] = rec["raw"].splitlines()[0]  # one logged prefix, ending before the named step
    rec["ranking"] = [rec["top"]]
    with pytest.raises(ValueError, match=refusal):
        _judge(method).evaluate(task)


@pytest.mark.parametrize("method, extra", [("step_by_step", "[0..99] VERDICT: NO"),
                                           ("binary_search", "[0-1 mid0] FIRST :: VERDICT: FIRST")])
def test_a_library_driver_that_logs_or_queries_differently_raises(method, extra, judge_corpus, monkeypatch):
    from auditable.llm import who_when

    task, _ = judge_corpus
    driver = who_when.PROTOCOLS[method]

    def logs_one_more(run, complete):
        pred, log = driver(run, complete)
        return pred, log + "\n" + extra

    def stops_early(run, complete):
        return {"top": 0, "ranking": [0]}, ""

    monkeypatch.setitem(who_when.PROTOCOLS, method, logs_one_more)
    with pytest.raises(ValueError, match="the library replay gives log headers"):
        _judge(method).evaluate(task)
    monkeypatch.setitem(who_when.PROTOCOLS, method, stops_early)
    with pytest.raises(ValueError, match="the library replay gives query count 0"):
        _judge(method).evaluate(task)


def test_a_cache_that_breaks_or_vanishes_after_discovery_is_refused_as_before(judge_corpus):
    # the factory skips a cache it cannot score, so the entries are discovered before the caches change
    task, caches = judge_corpus
    all_at_once, binary_search = _judge("all_at_once"), _judge("binary_search")
    caches["all_at_once"]["predictions"].pop("run-0")
    with pytest.raises(ValueError, match="unscoreable LLM-judge cache.*missing 1 expected"):
        all_at_once.evaluate(task)
    caches.pop("binary_search")
    with pytest.raises(FileNotFoundError, match="no LLM-judge cache"):
        binary_search.evaluate(task)


def test_the_prompt_hashes_cover_the_library_functions_themselves():
    from auditable.llm import who_when

    import catchbench.llm_judge as lj

    assert {m: lj._protocol_prompt_sha(m) for m in bc.PROMPT_SHAS} == bc.PROMPT_SHAS
    assert lj._PROTOCOLS == {"all_at_once": who_when._all_at_once, "step_by_step": who_when._step_by_step,
                             "binary_search": who_when._binary_search}


# --- the board comparison of tools/board_consumption.py -------------------------------------------

BOARD = ("[POST] post_detection :: metrics\n"
         "  method        AUC\n"
         "  example       0.700\n"
         "  random (matched) 0.500\n"
         "  control       0.500\n")
ONE = [("post_detection", "example")]
NO_DERIVED = ()


def test_a_changed_entry_passes_the_board_comparison():
    res = bc.compare(BOARD, BOARD.replace("0.700", "0.650"), ONE, NO_DERIVED)
    assert res["passed"], res


def test_an_unchanged_entry_fails_the_board_comparison():
    res = bc.compare(BOARD, BOARD, ONE, NO_DERIVED)
    assert not res["passed"]
    assert res["entries"]["post_detection | example"]["unchanged_in"] == ["[POST] post_detection :: metrics"]


def test_a_changed_row_outside_the_entries_fails_the_board_comparison():
    res = bc.compare(BOARD, BOARD.replace("0.700", "0.650").replace("control       0.500", "control       0.400"),
                     ONE, NO_DERIVED)
    assert not res["passed"] and res["unexpected_changes"]


@pytest.mark.parametrize("perturbed", [
    "[POST] post_detection :: metrics\n",
    BOARD.replace("  example       0.700\n", ""),
    BOARD.replace("0.700", "0.650").replace("  control       0.500\n", ""),
    BOARD.replace("0.700", "0.650") + "  extra         0.100\n",
], ids=["every-row-removed", "entry-removed", "control-removed", "row-added"])
def test_a_missing_or_added_row_fails_the_board_comparison(perturbed):
    res = bc.compare(BOARD, perturbed, ONE, NO_DERIVED)
    assert not res["passed"] and "different rows" in res["error"]


def test_row_labels_match_exactly_in_the_board_comparison():
    board = BOARD.replace("control       0.500", "random        0.500")
    res = bc.compare(board, board.replace("random        0.500", "random        0.450"), [("post_detection", "random")], NO_DERIVED)
    assert res["passed"], res  # "random (matched)" is a different row and stays unchanged


def test_every_sentinel_names_an_existing_binding():
    for spec in bc.SENTINELS:
        owner, name = bc.resolve(spec)
        assert callable(getattr(owner, name)), spec
