"""GRADE's experiment modules, reached through ``catchbench._reuse`` (``GRADE_DIR``) as the board tools reach them.

Returns the SWE-Gym, tau-bench and OpenHands modules and the pinned corpus revisions. The Hub stays offline unless
``HF_HUB_OFFLINE=0`` is set before import.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")

_GRADE = None


def grade() -> SimpleNamespace:
    global _GRADE
    if _GRADE is None:
        from catchbench import _reuse  # noqa: F401  (puts GRADE's experiment/ on sys.path)
        import agent_graph_openhands as openhands
        import agent_graph_swegym as swegym
        import agent_graph_tau_bench as tau
        from catchbench.corpora import CORPUS_REVISIONS

        _GRADE = SimpleNamespace(swegym=swegym, tau=tau, openhands=openhands,
                                 revisions={c.name: c.revision for c in CORPUS_REVISIONS})
    return _GRADE
