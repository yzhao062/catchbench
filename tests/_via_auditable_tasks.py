"""Synthetic stand-ins for the board's tasks, for the ``catchbench.via_auditable`` tests.

Each builder returns an object with ``setup()`` and exactly the fields ``via_auditable.views``
reads for that task, filled from seeded random step lists, so the consumption tests score every
migrated entry without downloading a corpus. The traces are small but large enough for the
protocols the entries run in (five grouped or stratified folds, both classes in every fold).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def trace(rng, n: int, *, max_deps: int = 3) -> list:
    """``n`` steps alternating decision and tool call, each depending on up to ``max_deps``
    earlier steps."""
    steps = []
    for i in range(n):
        k = int(rng.randint(0, min(i, max_deps) + 1)) if i else 0
        deps = sorted(int(d) for d in rng.choice(i, size=k, replace=False)) if k else []
        steps.append({"idx": i, "agent": f"agent{int(rng.randint(3))}",
                      "kind": "decision" if i % 2 == 0 else "tool_call", "deps": deps})
    return steps


def _task(**fields):
    return SimpleNamespace(setup=lambda: None, **fields)


def _pooled(lengths):
    return np.concatenate([np.full(n, r) for r, n in enumerate(lengths)])


def localization(seed: int = 0, n_runs: int = 15):
    """A POST localization task: runs with a decisive step each, their step texts, and the pooled
    step rows. Like Who&When, the steps record no dependencies."""
    rng = np.random.RandomState(seed)
    runs, offset, mistake_row = [], 0, {}
    for r in range(n_runs):
        steps = [{k: v for k, v in s.items() if k != "deps"} for s in trace(rng, int(rng.randint(5, 10)))]
        mistake = int(rng.randint(0, len(steps)))
        runs.append({"steps": steps, "mistake": mistake})
        mistake_row[r] = offset + mistake
        offset += len(steps)
    texts = [[f"step {s['idx']} by {s['agent']}: {s['kind']}" for s in run["steps"]] for run in runs]
    return _task(runs=runs, step_texts=texts, groups=_pooled([len(r["steps"]) for r in runs]),
                 mistake_row=mistake_row)


def detection(seed: int = 0, n_runs: int = 30):
    """A POST detection task: typed graphs of runs whose failed half carries longer and denser
    dependency chains, so the supervised layers have something to learn."""
    from auditable.graph import build_graph

    rng = np.random.RandomState(seed)
    y = np.array([r % 2 for r in range(n_runs)])
    graphs = [build_graph(trace(rng, int(rng.randint(6, 12)) + 4 * int(f), max_deps=1 + 2 * int(f)),
                          dependency="explicit", shared_resource=False) for f in y]
    return _task(graphs=graphs, y=y)


def streaming(seed: int = 0, n_runs: int = 30):
    rng = np.random.RandomState(seed)
    y = np.array([r % 2 for r in range(n_runs)])
    runs = [trace(rng, int(rng.randint(6, 12)) + 4 * int(f), max_deps=1 + 2 * int(f)) for f in y]
    return _task(runs=runs, y=y, prefixes=(0.25, 0.5, 1.0))


def gold(seed: int = 0, n_runs: int = 16):
    """A Gold localization task: one injected step per run, half stale-state and half dropped."""
    rng = np.random.RandomState(seed)
    steps, targets, kinds, injected_row, offset = [], [], [], {}, 0
    for r in range(n_runs):
        s = trace(rng, int(rng.randint(6, 11)))
        t = int(rng.randint(1, len(s)))
        steps.append(s)
        targets.append(t)
        kinds.append("stale" if r % 2 == 0 else "dropped")
        injected_row[r] = offset + t
        offset += len(s)
    return _task(steps=steps, targets=targets, kinds=kinds, groups=_pooled([len(s) for s in steps]),
                 injected_row=injected_row)


def attribution(seed: int = 0, n_runs: int = 20):
    """A Gold attribution task whose labels the run statistics only partly separate, so a
    perturbed statistic moves the ROC-AUC (a perfectly separated task stays at 1.0)."""
    rng = np.random.RandomState(seed)
    y = np.array([r % 2 for r in range(n_runs)])
    return _task(runs=[trace(rng, int(rng.randint(6, 12)), max_deps=3) for _ in y], y=y)


def stale(seed: int = 0, n_runs: int = 40):
    rng = np.random.RandomState(seed)
    return _task(injected=[trace(rng, int(rng.randint(6, 12)), max_deps=4) for _ in range(n_runs)],
                 clean=[trace(rng, int(rng.randint(6, 12)), max_deps=1) for _ in range(n_runs)],
                 fprs=(0.1, 0.25))


BUILDERS = {"post_localization": localization, "post_detection": detection, "live_streaming": streaming,
            "gold_localization": gold, "gold_attribution": attribution, "live_stale_state": stale}


def entry(factory_module: str, factory: str, label: str):
    """The board entry ``label`` as the production factory returns it."""
    import importlib

    for obj in getattr(importlib.import_module(factory_module), factory)():
        if obj.method_id == label:
            return obj
    raise LookupError(f"{factory} has no entry {label!r}")


def outputs(obj, task) -> dict:
    """Everything the board's tables read from ``obj`` on ``task``, by entry point: ``evaluate``
    and, where the entry has them, the per-graph scores, the per-prefix curve, the per-FPR detail
    and the per-run statistic."""
    out = {"evaluate": obj.evaluate(task)}
    if hasattr(obj, "scores"):
        out["scores"] = [np.asarray(s).tolist() for s in obj.scores(task)]
    if hasattr(obj, "auc_curve"):
        out["auc_curve"] = obj.auc_curve(task)
    if hasattr(obj, "detail"):
        out["detail"] = obj.detail(task)
    if hasattr(obj, "_fn"):
        out["_fn"] = [obj._fn(r) for r in getattr(task, "runs", [])[:5]]
    return out
