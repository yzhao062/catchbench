"""How an adapter obtains a library method, and the hook the consumption tests replace.

Every adapter builds its library methods through :func:`method` and hands every object whose
scores reach the board through :func:`consume`. ``consume`` returns its argument; the
consumption tests replace it (``monkeypatch.setattr(_build, "consume", ...)``) with a proxy that
alters the scores, and a board entry that then changes is reading the library's output.
Adapters call both through the module (``_build.method(...)``) so the replacement is seen.
"""
from __future__ import annotations

from typing import Any


def method(method_id: str, **kwargs: Any) -> Any:
    """A fresh instance of the library method ``method_id``, as the board reads it."""
    from auditable.methods import get_method

    return consume(get_method(method_id)(**kwargs))


def consume(obj: Any) -> Any:
    """The object whose outputs the board reads; the identity outside the consumption tests."""
    return obj


class Entry:
    """A migrated board entry: the original object's row label and supported tasks, the library
    method it runs through, and the original object itself, which tools that dispatch on the
    original classes unwrap (``getattr(method, "original", method)``)."""

    def __init__(self, original: Any, library_method: str) -> None:
        self.original = original
        self.method_id = original.method_id
        self.supports = set(original.supports)
        self.library_method = library_method

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.method_id!r} via {self.library_method}>"
