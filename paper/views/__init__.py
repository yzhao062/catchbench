"""GRADE-free views of the CatchBench board runs: exactly what the paper's LLM judges read.

    from paper.views import load_boards, iter_requests
    boards = load_boards()                      # SWE-Gym + tau-bench runs of data/firstk/folds.json, no GRADE
    for req in iter_requests(boards):           # view full (k grid + post) and the controls C1, C2, C3
        req.messages                            # the OpenAI-format chat request the judges received

Modules:

- ``_grade_vendor``  the loader and step functions vendored from GRADE (commit named in its header)
- ``boards``         pinned upstream fetch + selection of the folds.json runs + step-count check
- ``cut``, ``render``, ``models``, ``toks``  ported from ``catchbench-impact/cbi`` (visibility cut, fitted text,
                     R3 prompt, token counters of the fit); see each file's header for what changed
- ``build``          every request of a board, and ``request_sha256``
- ``check_hashes``   recompute ``request_sha256`` and compare it with the stored answer files

Importing this package loads nothing heavy.
"""
from pathlib import Path

KS = (4, 6, 8, 12, 16, 24, 32)
# The one marker for the full trace (the POST view), used by cut, render and the manifest alike.
POST = "post"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
FOLDS_PATH = PACKAGE_ROOT / "data" / "firstk" / "folds.json"

__all__ = ["KS", "POST", "PACKAGE_ROOT", "FOLDS_PATH", "load_boards", "iter_requests", "request_sha256"]


def __getattr__(name):  # lazy, so ``import paper.views`` stays light
    if name == "load_boards":
        from .boards import load_boards
        return load_boards
    if name in ("iter_requests", "request_sha256"):
        from . import build
        return getattr(build, name)
    raise AttributeError(name)
