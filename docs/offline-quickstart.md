# Quickstart

The PRE board scores offline from committed records. No model key, no corpus download, no GRADE
checkout, and no torch. It is a real board, not a toy: these are the same numbers the full run
prints.

```bash
python -m pip install "catchbench>=0.2.1"
catchbench --task pre        # about a second
```

These are installed-package commands. The floor is 0.2.1 because it is the first wheel that ships
only the 565 PRE records described here; 0.1.1 through 0.2.0 carry all 1187. `python run.py`,
`python tools/...`, and `pytest tests` are repository commands and require a clone. The complete
board also requires the GRADE checkout and optional dependencies described in
[The Full Board](full-board.md).

You get eleven scored rows over the 565 declared agent configurations the release ships, and a
per-source breakdown, because a pooled F1 over three different label processes hides more than it shows. Three of the
eleven rows are references rather than methods: the `flag_all` and `flag_none` floors, and an
oracle that reads the answer.

The POST, LIVE, and Gold boards need the GRADE bridge and about 320 MB of corpora, and take roughly
nine minutes. That path is under [The Full Board](full-board.md).
