"""Board entries computed through the ``auditable`` method library.

Since 0.1.3 the board computes 79 of its entries through ``auditable``'s method entry points.
Each board factory (``pre_methods``, ``post_localization_methods``, ...) still builds its
original method objects, in its original order, and passes them to :func:`route`, which
replaces every migrated entry with an adapter from this subpackage. An adapter reads the task
through a whitelisted view (``views``), asks a library method for the per-sample scores or
findings, and hands them to CatchBench's own evaluation code; data, labels, splits, protocols
and metrics stay in CatchBench. ``rows.ROWS`` lists every migrated entry with the library
method it runs through, and ``rows.KEPT`` the entries that stay original.

The original implementations are kept in their modules, because tools under ``tools/`` and
the committed sidecars refer to them by name; the board no longer calls their scoring code.

This module and ``rows`` import nothing beyond the standard library and ``auditable`` itself,
so the PRE path, which needs neither GRADE nor NumPy, can import them.
"""
from __future__ import annotations

import re

AUDITABLE_FLOOR = (0, 3, 0)


def _release(version: str) -> tuple:
    """The leading release numbers of a version string: ``"0.3.1rc1"`` -> ``(0, 3, 1)``."""
    parts = []
    for piece in version.split(".")[:3]:
        match = re.match(r"\d+", piece)
        if not match:
            break
        parts.append(int(match.group()))
    return tuple(parts)


def _check_auditable() -> str:
    import auditable

    version = getattr(auditable, "__version__", "")
    if _release(version) < AUDITABLE_FLOOR:
        floor = ".".join(map(str, AUDITABLE_FLOOR))
        raise ImportError(
            f"CatchBench computes its board through auditable>={floor}, but auditable {version or '(unknown)'} "
            f"is installed. Install it with `python -m pip install \"auditable>={floor}\"`."
        )
    return version


AUDITABLE_VERSION = _check_auditable()

from .rows import KEPT, ROWS, route  # noqa: E402

__all__ = ["AUDITABLE_FLOOR", "AUDITABLE_VERSION", "KEPT", "ROWS", "route"]
