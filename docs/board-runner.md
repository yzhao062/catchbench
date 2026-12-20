# Running the board check on a self-hosted runner

`verify.yml` finishes in about ninety seconds because it never runs the scoring board. `board.yml`
runs the whole board and compares it against `tests/golden/board.txt`, which takes roughly nine
minutes and fetches about 320 MB of corpora. That nine-minute figure is a local one, on a machine
where the Hugging Face cache persists between jobs. `board.yml` itself no longer runs on a
self-hosted machine: it runs on `ubuntu-latest`, on every push to `main` that touches the scored
paths, plus a weekly cron and manual dispatch. The corpora are fetched on every run rather than
cached, and the hosted job takes tens of minutes.

## Read this before registering a runner on a public repository

A self-hosted runner executes whatever a workflow tells it to, on hardware you own and inside your
network. On a public repository, anyone can open a pull request that changes both the workflow and
the code it runs. GitHub's own guidance is not to pair self-hosted runners with public repositories.

`board.yml` is written around that risk rather than ignoring it:

- it has no `pull_request` trigger, and a job-level `if` refuses to run for one even if a trigger is
  added later;
- it runs on pushes to `main`, which only a maintainer can make, plus a weekly schedule and manual
  dispatch;
- it lives in its own file, so a repository with no runner registered sees no queued job.

Before this repository goes public, confirm in **Settings, Actions, General** that
*Fork pull request workflows* is set so that workflows from outside collaborators require approval.
If you would rather not accept the residual risk at all, delete `board.yml` and run
`python tools/check_board.py` by hand before each release; the check itself does not need CI.

## Machine prerequisites

Python 3.10 or newer, git, and a working `pip`. A CUDA driver is optional: the PyGOD rows run on CPU
without one, more slowly. On an ARM64 machine such as a DGX Spark, the compiled PyTorch Geometric
backend is available (`pyg_lib` publishes `manylinux_2_27_aarch64` wheels for the CUDA builds), so
the graph-AD path works there.

## Register the runner

From the repository's **Settings, Actions, Runners, New self-hosted runner**, follow the commands
GitHub shows for Linux ARM64. When it asks for labels, accept the defaults so the runner carries
`self-hosted`, `linux`, and `ARM64`. `board.yml` selects `ubuntu-latest` today, so a runner
registered this way stays idle until its `runs-on` is pointed at those labels. Then install it as a
service so it survives a reboot:

```bash
./config.sh --url https://github.com/<owner>/<repo> --token <token> --labels self-hosted,linux,ARM64
sudo ./svc.sh install
sudo ./svc.sh start
```

## How the board checker compares scores

The 0.2.0 `tests/golden/board.txt` was generated on Linux x86-64; the earlier goldens came from the
maintainer's Windows workstation with a CUDA build of PyTorch, and ubuntu CI reproduced them. Three CI runs
settled the rule: the checker allows an absolute difference of 0.005 for two torch-backed rows and compares
every other value on the board exactly. The paragraphs
below carry that history and the reasoning behind the bound.

Linux ARM64 is the platform still untested, because no runner has ever been registered there. The
PyGOD rows go through torch and a compiled sampler, and those can differ across BLAS implementations
and builds. If an ARM64 job differs, retain its produced board and diagnose the difference against the pinned
code, corpus, and dependency revisions. Update the golden only after a deliberate scoring change,
using the regeneration procedure below and explaining the numerical diff.

Do not respond by widening `check_board.py`'s tolerance. Exact comparison is what makes the check
worth having; a tolerance hides the small real movements it exists to catch. One narrow exception is
already in place and should stay narrow: the checker allows the two rows named in `TORCH_ROW_PREFIXES` an
absolute difference of `NEURAL_TOLERANCE`, because on ubuntu CI the float kernels underneath torch gave those two values a
digit or two apart from the golden. That list named three model
families until 2026-09-08, which covered seventeen board lines and forty of the board's 653 values
while only two rows had ever been seen to move. It now names those two rows and nothing else.

Two independent CI runs produced the same two values, so the difference was first recorded as
between platforms rather than between runs. A scheduled run on 2026-09-08 withdrew that reading with
a third value for `pygod-anomalydae`, 0.485, on the same commit; the same run changed one line of
274 and left the other sixteen previously tolerated rows byte-exact. Add a row to the list only with
a produced board showing it move, which every board run now uploads whether it passes or fails.

`tests/test_board_tolerance.py` holds that hole open no wider: a torch row that moves further fails,
a torch row never observed to move is compared exactly, a non-torch row fails on its last digit, a
renamed method is never reconciled, a difference sitting exactly on the bound is tolerated rather
than lost to binary floating point, and the tolerance may not exceed the seed variance the paper
publishes.

## Regenerating the golden

Whenever a board number changes on purpose:

```bash
python tools/check_board.py --update
```

Put the resulting diff in the commit message. A golden update with no explanation is indistinguishable
from a result quietly moving.
