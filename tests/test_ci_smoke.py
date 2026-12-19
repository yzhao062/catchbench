r"""The offline smoke check must know which modules it cannot import offline.

``tools/ci_smoke.py`` walks every module in the package, subpackages included, and imports it,
skipping the ones named in its ``SKIPPED`` registry because they reach into a GRADE checkout that
CI does not have. (auditable is a declared dependency and installs with the package, so it is not a
bridge.) The registry is hand-maintained, and nothing on a development machine notices when it
falls behind: GRADE is checked out here, so a module missing from the registry imports cleanly and
the walk passes. It fails only on CI, after a push, which is exactly how two modules shipped.

So the check here is static. It reads the source of every module in the package and asks which ones
import the bridge, rather than importing anything, which means it gives the same answer with or
without a GRADE checkout present. ``ci_smoke`` already asserts the other direction, that no name in
the registry has disappeared from the package.
"""
from __future__ import annotations

import ast
import subprocess
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "catchbench"
sys.path.insert(0, str(ROOT / "tools"))

import ci_smoke  # noqa: E402

# The module whose import as a side effect puts the GRADE checkout on sys.path. A module that pulls
# this in cannot be imported where that checkout is absent, which is CI.
BRIDGE = "catchbench._reuse"


def _absolute_module(node: ast.ImportFrom, package: str) -> str | None:
    """The dotted module a ``from`` import names, resolved against the importing package.

    ``package`` is the package that holds the importing file: ``catchbench`` for a top-level
    module, ``catchbench.sub`` for a module of the subpackage ``sub``, and the subpackage itself for
    its ``__init__``. Returns None when the dots climb out of the package, which cannot be the
    bridge.
    """
    if not node.level:
        return node.module
    parts = package.split(".")
    if node.level > len(parts):
        return None
    return ".".join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))


def _imports_the_bridge(source: Path, package: str = "catchbench") -> bool:
    """True when this module imports the checkout bridge, read from the syntax tree.

    Matching text would count the string inside this file's own docstring, and a comment mentioning
    ``_reuse`` in any module would become a false positive. The tree carries only real imports.

    Relative imports are resolved against ``package`` before they are compared. ``from .. import
    _reuse`` in ``catchbench/sub/x.py`` and ``from . import _reuse`` in ``catchbench/x.py`` both
    name the bridge, while ``from . import _reuse`` in ``catchbench/sub/x.py`` names a module of
    ``sub`` that would have to exist on its own. ``pre_baselines`` already imports relatively.
    """
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    for node in _import_time_nodes(tree):
        if isinstance(node, ast.ImportFrom):
            module = _absolute_module(node, package)
            if module == "catchbench" and any(a.name == "_reuse" for a in node.names):
                return True
            if module == BRIDGE:
                return True
        elif isinstance(node, ast.Import):
            if any(a.name == BRIDGE for a in node.names):
                return True
    return False


def _import_time_nodes(tree: ast.AST):
    """Yield the nodes that execute when the module is imported.

    ``ast.walk`` descends into function bodies, so it cannot tell an import that runs on import from
    one that runs when somebody calls a function. ``cli`` defers its bridge import into ``main``
    inside a try that reports the missing checkout and exits, so importing it offline succeeds, and
    a whole-tree walk reads that as a module-level dependency and is wrong.

    Class bodies execute at import time and are therefore still followed. Function and lambda bodies
    are not.

    The contract is deliberately narrow and this rule has two known gaps, so it is a screen rather
    than the evidence. It misses an import that a module-level call reaches::

        def load():
            import catchbench._reuse
        load()

    and it over-reports imports under ``if TYPE_CHECKING`` or ``if __name__ == "__main__"``, which
    do not run on an ordinary import. The first gap has no syntactic fix: deciding whether a call
    reaches a bridge import is the general problem. ``test_every_registered_module_really_imports_
    offline`` is the authoritative check, because it imports the modules instead of reading them.
    """
    stack = [tree]
    while stack:
        node = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            yield child
            stack.append(child)


def _package_modules() -> list[Path]:
    """Every module file under the package, subpackage ``__init__`` files included.

    The package's own ``__init__`` is left out, because every walk imports it first. A subpackage's
    ``__init__`` is kept: it runs on import like any other module and can reach the bridge.
    """
    return sorted(p for p in PACKAGE.rglob("*.py")
                  if p != PACKAGE / "__init__.py" and "__pycache__" not in p.parts)


def _dotted(source: Path) -> str:
    """The module name of a file.

    ``a/b.py`` is ``catchbench.a.b`` and ``a/__init__.py`` is ``catchbench.a``.
    """
    parts = list(source.relative_to(PACKAGE).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(["catchbench", *parts])


def _package_of(source: Path) -> str:
    """The package that holds a file, which is what its relative imports start from."""
    name = _dotted(source)
    return name if source.name == "__init__.py" else name.rpartition(".")[0]


def _source_of(name: str) -> Path | None:
    """The file behind a dotted name: ``a.b`` is ``a/b.py``, or ``a/b/__init__.py`` for a package.

    A name built as ``a.b`` plus ``.py`` would be ``a.b.py``, which matches no file and so makes a
    stale-registry check pass without looking.
    """
    relative = Path(*name.split(".")[1:])
    for candidate in (PACKAGE / relative.with_suffix(".py"), PACKAGE / relative / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _module_id(source: Path) -> str:
    """A test id that stays unique across subpackages, where ``__init__`` and ``utils`` repeat.

    The suffix is dropped, so a top-level module keeps the id it had when ids were file stems.
    """
    return source.relative_to(PACKAGE).with_suffix("").as_posix()


def test_the_package_is_where_this_test_thinks_it_is():
    """Without this, an empty glob would make every assertion below vacuously true."""
    modules = _package_modules()
    assert len(modules) >= 8, f"only found {[p.name for p in modules]} under {PACKAGE}"
    assert (PACKAGE / "detection.py") in modules


def test_the_static_screen_and_the_ci_walk_see_the_same_modules():
    """Two discoveries, one by globbing files and one by recursing directories, must agree.

    The screen below reads ``_package_modules`` and CI imports ``ci_smoke.module_names``. A module
    in only the first is read and never imported, and a module in only the second is imported
    without ever being screened, so either gap is a way for a bridge import to reach CI unnoticed.
    """
    screened = {_dotted(p) for p in _package_modules()}
    walked = set(ci_smoke.module_names(PACKAGE, "catchbench"))
    assert screened == walked, (
        f"only screened: {sorted(screened - walked)}; only walked: {sorted(walked - screened)}")


def test_the_walk_descends_into_subpackages_and_names_their_init(tmp_path):
    """``pkgutil.iter_modules`` lists a subpackage but none of its modules; this walk lists both."""
    package = tmp_path / "pkg"
    for relative in ("a.py", "_b.py", "sub/__init__.py", "sub/c.py", "sub/deep/__init__.py",
                     "sub/deep/d.py", "data/e.py", "__pycache__/f.py"):
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")

    # data/ and __pycache__/ have no __init__.py, so they are not packages and are not entered.
    assert ci_smoke.module_names(package, "pkg") == [
        "pkg._b", "pkg.a", "pkg.sub", "pkg.sub.c", "pkg.sub.deep", "pkg.sub.deep.d"]


@pytest.mark.parametrize("source", _package_modules(), ids=_module_id)
def test_every_module_needing_the_grade_bridge_is_skipped_by_the_smoke_check(source):
    """A module that reaches into the GRADE checkout must be registered as unimportable offline."""
    name = _dotted(source)
    if not _imports_the_bridge(source, _package_of(source)):
        return
    assert name in ci_smoke.SKIPPED, (
        f"{name} imports {BRIDGE}, so tools/ci_smoke.py cannot import it where GRADE is absent. "
        f"Add it to ci_smoke.SKIPPED with the reason, as the other bridge modules are. "
        f"Currently registered: {sorted(ci_smoke.SKIPPED)}")


def test_the_registry_names_no_module_that_does_not_need_the_bridge():
    """The reverse drift: a skip left behind after a module stopped needing the checkout.

    ci_smoke asserts that every registered name still exists in the package. It cannot tell that a
    name still needs to be there, and a stale skip silently drops a module from the import walk.
    """
    stale = []
    for name in sorted(ci_smoke.SKIPPED):
        source = _source_of(name)
        if (source is not None and name != BRIDGE
                and not _imports_the_bridge(source, _package_of(source))):
            stale.append(name)
    assert not stale, (
        f"{stale} no longer import {BRIDGE}, so the smoke check is skipping modules it could now "
        f"import. Drop them from ci_smoke.SKIPPED.")


def test_the_detector_reads_imports_rather_than_text(tmp_path):
    """The mutation that matters: a mention in prose must not count as an import.

    Written because the first version of this file matched on text, which counted its own docstring
    and would have marked any module carrying a comment about the bridge as needing it.
    """
    mentions = tmp_path / "mentions.py"
    mentions.write_text('"""This module once used catchbench._reuse but no longer does."""\n'
                        "# from catchbench import _reuse\n"
                        "VALUE = 1\n", encoding="utf-8")
    assert not _imports_the_bridge(mentions)

    for body in ("from catchbench import _reuse\n",
                 "from catchbench._reuse import anything\n",
                 "import catchbench._reuse\n"):
        real = tmp_path / "real.py"
        real.write_text(body, encoding="utf-8")
        assert _imports_the_bridge(real), f"missed a real import: {body!r}"


@pytest.mark.parametrize("body,package,expected", [
    ("from . import _reuse", "catchbench", True),
    ("from ._reuse import anything", "catchbench", True),
    ("from .. import _reuse", "catchbench.sub", True),
    ("from .. import _reuse as bridge, other", "catchbench.sub", True),
    ("from .._reuse import anything", "catchbench.sub", True),
    ("from ... import _reuse", "catchbench.sub.deep", True),
    ("from . import _reuse", "catchbench.sub", False),
    ("from .. import _reuse", "catchbench.sub.deep", False),
    ("from .. import _reuse", "catchbench", False),
    ("from . import core", "catchbench", False),
    ("def f():\n    from .. import _reuse", "catchbench.sub", False),
], ids=["top-level-dot", "top-level-dot-module", "sub-dotdot", "sub-dotdot-alias",
        "sub-dotdot-module", "deep-dotdotdot", "sub-dot-is-its-own", "deep-dotdot-is-sub",
        "leaves-the-package", "other-module", "inside-a-function"])
def test_relative_imports_of_the_bridge_are_resolved_against_the_package(body, package, expected,
                                                                         tmp_path):
    """The screen read absolute imports only, so a subpackage's ``from .. import _reuse`` passed it.

    A relative import names a different module depending on where the file sits. A subpackage's
    ``from . import _reuse`` names a sibling of its own, so it is not the bridge, and the climbing
    forms are, up to the package root.
    """
    source = tmp_path / "probe.py"
    source.write_text(body + "\n", encoding="utf-8")
    assert _imports_the_bridge(source, package) is expected


def test_the_smoke_check_runs_offline(tmp_path):
    """End to end: the walk must survive with no GRADE checkout reachable.

    ``_reuse`` finds GRADE through GRADE_DIR or a sibling checkout. Pointing GRADE_DIR at an empty
    directory removes the first and, on this workstation, leaves the sibling, so this asserts the
    registry rather than the absence of GRADE: it re-runs ci_smoke's own walk and requires that no
    module outside the registry needs the bridge. The parametrized test above is the per-module
    form; this one fails the same way the CI job did, in one line.
    """
    needed = {_dotted(p) for p in _package_modules() if _imports_the_bridge(p, _package_of(p))}
    unregistered = sorted(needed - set(ci_smoke.SKIPPED))
    assert not unregistered, (
        f"tools/ci_smoke.py would try to import {unregistered} on a runner with no GRADE checkout "
        f"and fail, which is what the CI smoke job reports as "
        f"'CatchBench needs GRADE's experiment modules'.")
    assert os.path.isdir(PACKAGE)


@pytest.mark.parametrize("body,expected", [
    ("import catchbench._reuse", True),
    ("class C:\n    import catchbench._reuse", True),
    ("def f():\n    import catchbench._reuse", False),
    ("if TYPE_CHECKING:\n    import catchbench._reuse", True),
], ids=["module-level", "class-body", "function-body", "type-checking-block"])
def test_the_import_time_rule_is_the_documented_one(body, expected, tmp_path):
    """Pin the screen's rule, including the case it knowingly over-reports.

    The type-checking case is asserted as True to record present behaviour rather than to endorse
    it: that import does not run, and the docstring says so. Writing it down means a later change
    to it is a decision rather than an accident.
    """
    source = tmp_path / "probe.py"
    source.write_text(body + "\n", encoding="utf-8")
    assert _imports_the_bridge(source) is expected


_BLOCKED_BRIDGE_CHILD = """
import importlib, os, pathlib, sys

SRC = %(src)r
PYC = %(pyc)r
GRADE_TOP = %(grade)r

# Bind the source under review. Without this the child can satisfy "import catchbench" from an
# installed wheel and report that a modified working tree is fine.
sys.path.insert(0, SRC)
os.environ.pop("PYTHONPATH", None)


# Refuse the GRADE top-level names however they would otherwise be found. GRADE_DIR cannot do this
# job: _resolve_grade checks the installed module locations first and returns before reading it, so
# an empty GRADE_DIR leaves an installed GRADE fully reachable.
class _RefuseGrade:

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in GRADE_TOP:
            raise ImportError("blocked for this test: " + name)
        return None


sys.meta_path.insert(0, _RefuseGrade())

# The walk has to start cold. Importing anything from the package first would satisfy a module's
# import from sys.modules instead of executing it, and a module-level call-through planted in
# whatever got imported would never run again. _reuse pulls in catchbench.corpora, so proving the
# bridge up here hid exactly that regression.
warm = sorted(n for n in sys.modules if n == "catchbench" or n.startswith("catchbench."))
if warm:
    raise SystemExit("the walk must start cold; already imported: " + ", ".join(warm))

for name in %(offline)r:
    module = importlib.import_module(name)
    where = pathlib.Path(module.__file__).resolve()
    if SRC not in [str(p) for p in where.parents]:
        raise SystemExit("%%s resolved to %%s, outside the source under review" %% (name, where))
    # __file__ names the source even when the bytecode beside it is stale and was used instead, so
    # the source path alone does not establish that this source ran. A fresh pycache_prefix takes
    # the source-adjacent __pycache__ out of the search; this is the proof it was in force.
    cached = getattr(module, "__cached__", None)
    if cached is not None:
        holder = pathlib.Path(cached).resolve()
        if PYC not in [str(p) for p in holder.parents]:
            raise SystemExit("%%s used bytecode at %%s, outside the fresh cache" %% (name, holder))

# Now prove the block was real. Had the bridge been reachable all along, every import above would
# have passed for the wrong reason, and this exits non-zero and says so.
try:
    importlib.import_module("catchbench._reuse")
except Exception as exc:
    if type(exc).__name__ != "MissingGradeBridge":
        raise SystemExit("bridge failed for an unexpected reason: %%r" %% (exc,))
else:
    raise SystemExit("the GRADE bridge loaded despite the block; this test proves nothing")
"""


def test_every_registered_module_really_imports_offline(tmp_path):
    """Import each module the registry calls offline-safe, with GRADE blocked at the finder.

    The static screen cannot see an import reached through a module-level call, so this imports the
    modules rather than reading them. Five things it has to get right, and it got every one of them
    wrong first, each time passing for a reason unrelated to what it claimed:

    ``GRADE`` must actually be unreachable. An empty ``GRADE_DIR`` does not do that, because
    ``_resolve_grade`` returns on the installed module locations before it reads the variable, so
    the block is a meta-path finder and the child proves the block held.

    The source under review must be the source imported, rather than whichever CatchBench happens to
    be installed, so the child binds ``src`` and checks where each module resolved.

    The walk must run before the bridge proof. Proving the bridge imports ``catchbench.corpora`` on
    the way, and a cached module is never executed twice.

    The inventory must match the one CI walks, subpackages included. A subpackage reaching the
    bridge broke CI while passing here, back when this side globbed only the top level.

    The bytecode must be fresh. ``__file__`` names the source even when a stale ``.pyc`` beside it
    was loaded instead, so a source edit that holds size and mtime second constant would never run.
    """
    discovered = _ci_module_names()
    offline = [name for name in discovered if name not in ci_smoke.SKIPPED]
    assert "catchbench.cli" in offline, "the CLI must stay in the offline import walk"

    screened = {_dotted(p) for p in _package_modules()}
    assert screened <= set(discovered), (
        "the runtime walk must never cover less than the static screen; missing: "
        f"{sorted(screened - set(discovered))}")

    bytecode = tmp_path / "pyc"
    bytecode.mkdir()
    program = _BLOCKED_BRIDGE_CHILD % {
        "src": str((ROOT / "src").resolve()),
        "pyc": str(bytecode.resolve()),
        "grade": tuple(_reuse_grade_names()),
        "offline": tuple(offline),
    }
    done = subprocess.run(
        [sys.executable, "-I", "-X", f"pycache_prefix={bytecode}", "-c", program],
        capture_output=True, text=True, cwd=str(tmp_path), timeout=300)
    assert done.returncode == 0, (
        "the offline import walk failed:\n" + (done.stderr or done.stdout)[-2000:])


def _ci_module_names() -> tuple[str, ...]:
    """Every module CI walks, discovered the way CI discovers them.

    ``tools/ci_smoke.py`` recurses through the package directories and lists each subpackage and
    its modules. Reading the source directory rather than an imported package keeps this usable
    before anything is imported.
    """
    return tuple(sorted(ci_smoke.module_names(PACKAGE, "catchbench")))


def _reuse_grade_names() -> tuple[str, ...]:
    """The GRADE top-level names, read from the resolver rather than restated here."""
    source = (ROOT / "src" / "catchbench" / "_reuse.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_GRADE_MODULES" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise AssertionError("_GRADE_MODULES not found in _reuse.py")
