"""The two workflows pin the same third-party versions, so hold them equal.

verify.yml and board.yml each install torch and each clone GRADE at a commit, and both pins are
written out in full in both files. Nothing else compares them. A board scored against one torch
build while the graph contract tests run against another is a difference that produces no error and
that nobody would think to look for, and a GRADE bridge at two different commits means the corpus
loaders differ between the job that checks the board and the job that checks the tests.

The pins are duplicated rather than centralized because a GitHub Actions workflow cannot import a
value from another workflow. A repository variable could hold them, but it moves the pin out of the
diff a reviewer reads and into a settings page nobody opens. Keeping the duplication visible and
asserting the equality here is the trade this file makes.

The same file holds the library pin. Every step that installs CatchBench itself passes
``.github/ci-constraints.txt`` with ``-c``, and that file names the one ``auditable`` version the
board is computed with. Without it a library release moves a board row on the next CI run with no
commit here to explain it, and a step that forgets the flag looks like every other install.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest


GITHUB = Path(__file__).resolve().parent.parent / ".github"
WORKFLOWS = GITHUB / "workflows"
VERIFY = WORKFLOWS / "verify.yml"
BOARD = WORKFLOWS / "board.yml"
CONSTRAINTS = GITHUB / "ci-constraints.txt"
CONSTRAINT_FLAG = "-c .github/ci-constraints.txt"

_GRADE_CLONE = re.compile(r"grade\.git\s")
_GRADE_PIN = re.compile(r"git -C \S+ checkout --quiet ([0-9a-f]{40})")
_TORCH_PIN = re.compile(r'TORCH_VERSION:\s*"([^"]+)"')
_TORCH_INSTALL = re.compile(r'torch==\$\{TORCH_VERSION\}')
_PYG_INDEX = re.compile(r'data\.pyg\.org/whl/torch-\$\{TORCH_VERSION\}\+cpu\.html')
# `-e .`, `-e ".[dev]"` and `-e ".[full,dev]"` install this repository. `-e "../grade[experiments]"`
# does not match: after the first dot the pattern wants a bracket, a quote, or the end of the word.
_PROJECT_INSTALL = re.compile(r'-e\s+"?\.(?:\[[^\]]*\])?"?(?=\s|$)')


@pytest.fixture(scope="module")
def texts() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in (VERIFY, BOARD)}


def _job(text: str, name: str) -> str:
    """One job's block of a workflow, cut at the next job key two spaces in."""
    match = re.search(rf"(?ms)^  {re.escape(name)}:\s*$(.*?)(?=^  [a-z][\w-]*:\s*$|\Z)", text)
    assert match, f"no job named {name!r}"
    return match.group(1)


def _install_lines(text: str) -> list[str]:
    """Every `pip install` command line, comments left out."""
    return [line.strip() for line in text.splitlines()
            if "pip install" in line and not line.strip().startswith("#")]


def test_both_workflows_exist(texts):
    assert set(texts) == {"verify.yml", "board.yml"}


def test_the_grade_commit_pin_is_the_same_in_both(texts):
    pins = {name: set(_GRADE_PIN.findall(text)) for name, text in texts.items()}
    for name, found in pins.items():
        assert len(found) == 1, f"{name} pins GRADE at {sorted(found) or 'nothing'}"
    assert pins["verify.yml"] == pins["board.yml"], (
        f"verify.yml clones GRADE at {pins['verify.yml']} and board.yml at {pins['board.yml']}; "
        "the two jobs would load the corpora through different code")


def test_the_torch_version_pin_is_the_same_in_both(texts):
    pins = {name: set(_TORCH_PIN.findall(text)) for name, text in texts.items()}
    for name, found in pins.items():
        assert len(found) == 1, f"{name} declares TORCH_VERSION as {sorted(found) or 'nothing'}"
    assert pins["verify.yml"] == pins["board.yml"], (
        f"verify.yml pins torch {pins['verify.yml']} and board.yml pins {pins['board.yml']}; "
        "the board would be scored against a different build than the contract tests use")


@pytest.mark.parametrize("name", ["verify.yml", "board.yml"])
def test_the_pyg_index_is_derived_from_the_pin_rather_than_written_again(texts, name):
    """A literal version in the index URL is how the two halves drift apart within one file."""
    text = texts[name]
    assert _TORCH_INSTALL.search(text), f"{name} should install torch=={{TORCH_VERSION}}"
    assert _PYG_INDEX.search(text), (
        f"{name} should point pyg_lib at the index for ${{TORCH_VERSION}}+cpu rather than at a "
        "version written out a second time")


def test_board_does_not_ask_for_a_runner_that_has_to_be_registered(texts):
    """The reason this file exists: board.yml queued forever against a runner nobody had.

    A self-hosted label is a legitimate choice, but it is one that fails silently. The job neither
    passes nor fails; it waits, and the workflow's status never reaches the commit. If this pin is
    ever moved back to self-hosted, that has to be a decision someone makes with a runner already
    registered, rather than a line that looks like every other runs-on.
    """
    assert "self-hosted" not in texts["board.yml"] or "runs-on: ubuntu" in texts["board.yml"], (
        "board.yml asks for a self-hosted runner; confirm one is registered for this repository "
        "before merging, because an unregistered label makes the job queue silently forever")


@pytest.mark.parametrize("name,count", [("verify.yml", 3), ("board.yml", 1)])
def test_every_catchbench_install_step_carries_the_constraint_file(texts, name, count):
    """The count is pinned too, so a new install step cannot appear without anyone choosing a pin.

    verify.yml installs this repository in the tests job, the graph-AD job, and the smoke job, and
    board.yml installs it once. A step added later that installs it without `-c` would let the
    library float in that job alone, and its board rows would disagree with the other jobs' with no
    commit to explain it.
    """
    installs = [line for line in _install_lines(texts[name]) if _PROJECT_INSTALL.search(line)]

    assert len(installs) == count, f"{name} installs CatchBench in {len(installs)} step(s): {installs}"
    for line in installs:
        assert CONSTRAINT_FLAG in line, f"{name} installs CatchBench without {CONSTRAINT_FLAG}: {line}"


@pytest.mark.parametrize("name", ["verify.yml", "board.yml"])
def test_the_grade_install_steps_do_not_carry_the_constraint_file(texts, name):
    """The constraint file is about auditable. GRADE has its own pinned commit, and no `-c` applies."""
    grade_installs = [line for line in _install_lines(texts[name]) if "grade" in line]

    assert grade_installs, f"{name} has no GRADE install step to check"
    for line in grade_installs:
        assert "-c " not in line, f"{name} passes a constraint file to a GRADE install: {line}"


def test_the_constraint_file_pins_auditable_to_the_board_version():
    """One requirement line, `==`, so the library cannot move without a commit in this repository."""
    lines = [line.strip() for line in CONSTRAINTS.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.strip().startswith("#")]

    assert lines == ["auditable==0.3.0"], (
        f"{CONSTRAINTS.name} should hold exactly `auditable==0.3.0`, found {lines}; moving the "
        "library is a decision the board's golden file has to follow in the same commit")


def test_board_runs_when_the_constraint_file_changes(texts):
    """A pin bump moves board rows, and a workflow with a paths filter only runs on listed paths."""
    assert '".github/ci-constraints.txt"' in texts["board.yml"], (
        "board.yml's paths filter does not list the constraint file, so changing the pin would "
        "not run the board")


def test_the_graph_ad_job_pins_the_same_grade_commit_as_the_tests_job(texts):
    """The graph-AD job now loads the GRADE bridge too, and a second commit would be a second GRADE."""
    jobs = {job: _job(texts["verify.yml"], job) for job in ("tests", "graph-ad")}
    pins = {job: _GRADE_PIN.findall(block) for job, block in jobs.items()}

    for job, found in pins.items():
        assert len(found) == 1, f"the {job} job pins GRADE at {found or 'nothing'}"
    assert pins["tests"] == pins["graph-ad"], (
        f"the tests job clones GRADE at {pins['tests']} and the graph-ad job at {pins['graph-ad']}; "
        "the two would load the corpora through different code")


def test_the_graph_ad_job_installs_grade_and_points_its_tests_at_it(texts):
    """Importing the bridged modules needs the clone, the install, and GRADE_DIR on the pytest step."""
    job = _job(texts["verify.yml"], "graph-ad")

    assert _GRADE_CLONE.search(job), "the graph-ad job does not clone GRADE"
    assert 'pip install -e "../grade[experiments]"' in job
    # the environment must sit on the pytest step itself, not on a neighbouring step
    step = re.search(r"(?ms)^      - name: Run the graph-AD contract\s*$(.*?)(?=^      - name:|\Z)", job)
    assert step, "the graph-ad job has no 'Run the graph-AD contract' step"
    assert 'GRADE_DIR: ${{ github.workspace }}/../grade' in step.group(1)
    assert 'PYTHONHASHSEED: "0"' in step.group(1)
