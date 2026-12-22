# Obtaining the Withheld Records

The data release ships a third-party PRE record only when its declared licence is open and that
licence's file was retrieved at the recorded revision; the 56 records CatchBench wrote ship as well. 622 of the 1187 records the paper scores do not meet that rule, so
they are not in this repository. This page says which ones, why, where each one comes from, and how to
rebuild it and check the rebuild.

## What is withheld, and why

A record in `data/pre/{crewai,injecagent,mcp,n8n,sweagent,synthetic}.json` is **shipped** when

- its source is `synthetic` (written by CatchBench), or
- its `provenance.license` is `MIT`, `Apache-2.0`, `GPL-3.0`, `AGPL-3.0-only`, or `CC-BY-4.0`, and its
  project is not marked UNRESOLVED in `third_party/licenses/MIT-crewai.md`, `MIT-mcp.md`, or
  `CANONICAL-TEXTS.md` (UNRESOLVED means the licence file pinned at the record's revision could not be
  retrieved; the project is matched by GitHub owner and repository, ignoring case).

Every other record is **withheld**. `tools/emit_pre_release_split.py` applies the rule and writes the
result:

| Source | Shipped | Withheld | Why withheld |
|---|---|---|---|
| crewai | 66 | 232 | 148 declare `NOASSERTION`; 84 declare MIT or Apache-2.0 but their project is UNRESOLVED |
| injecagent | 340 | 0 | |
| mcp | 103 | 41 | 27 declare `NOASSERTION`; 1 declares `BUSL-1.1`; 13 declare an open licence but their project is UNRESOLVED |
| n8n | 0 | 219 | all declare `NOASSERTION` (n8n's terms let other users view, use, and adapt a shared template, and give the distribution right to n8n) |
| sweagent | 0 | 130 | all declare `NOASSERTION` (`swe-bench/experiments` states no licence) |
| synthetic | 56 | 0 | |
| **total** | **565** | **622** | |

- [`data/pre/RELEASE_SPLIT.json`](../data/pre/RELEASE_SPLIT.json) lists every instance id as shipped or
  withheld, with its source and the reason.
- [`data/pre/withheld.json`](../data/pre/withheld.json) holds one entry per withheld record: the
  instance id, source, and `provenance` (`repo`, `commit`, `path`, declared `license`) exactly as the
  record had them; `row_sha256`; the labels with every capability name replaced by its SHA-256; and
  `declared_capability_sha256`, the SHA-256 of each declared capability name in declaration order. It
  holds no capability name, spec token, or other text taken from the upstream source.

`row_sha256` is the SHA-256 of `json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`
for the full record. A name's hash is the SHA-256 of its UTF-8 bytes.

## Where each source lives

| Source | Upstream | Pointer in `provenance` |
|---|---|---|
| crewai | GitHub projects, at a pinned commit | `repo`, `commit`, and `path` of the agent YAML |
| mcp | Model Context Protocol registry servers (`https://registry.modelcontextprotocol.io/v0/servers`); the tools are read from each server's live `tools/list` | `repo` (GitHub URL) and `commit` of the project; the id `mcp-NNNN-<slug>` carries the server's place in the harvest's source list |
| n8n | the n8n template API, `https://api.n8n.io/api/templates/workflows/<id>` | `path` is the template id |
| sweagent | the SWE-bench submission bucket, `https://swe-bench-submissions.s3.amazonaws.com/lite/20240728_sweagent_gpt4o/trajs/<instance_id>.traj` | `commit` is the submission label; the instance id is the SWE-bench instance |

n8n templates and the SWE-bench bucket are mutable locations, so `commit` there names a place rather than
a version. The MCP tool lists are live, and a project's `commit` in the record is the revision the harvest
saw; the repository has usually moved on.

## Re-harvest

Install the tools extra in a clone with `python -m pip install -e ".[tools]"`; the CrewAI harvester needs
`pyyaml`, and the CrewAI and MCP harvesters need `git` and network access. Write the output outside the
clone, so that no withheld record lands in the data tree:

```bash
python tools/pre_harvest_crewai.py --output ../catchbench-withheld/crewai.json
python tools/pre_harvest_mcp.py --allow-missing --output ../catchbench-withheld/mcp.json
python tools/pre_harvest_n8n.py --output ../catchbench-withheld/n8n.json
python tools/pre_harvest_sweagent.py --out ../catchbench-withheld/sweagent.json
```

Each run writes the whole source: the crewai harvester clones every project and numbers its rows after
de-duplication, the mcp harvester queries the registry for every server name in its source list, the n8n
harvester walks its list of template ids until it has 220 rows, and the sweagent harvester reads its
instance ids from `data/pre/withheld.json`. A project, server, or template that no longer exists is
skipped with a `skip` line. To fetch single records instead:

```bash
python tools/pre_harvest_crewai.py --repo OWNER/NAME --output ../catchbench-withheld/crewai.json
python tools/pre_harvest_mcp.py --server REGISTRY/NAME --allow-missing --min-servers 1 --output ../catchbench-withheld/mcp.json
python tools/pre_harvest_n8n.py --template-id TEMPLATE_ID --output ../catchbench-withheld/n8n.json
python tools/pre_harvest_sweagent.py --instance-id INSTANCE_ID --out ../catchbench-withheld/sweagent.json
```

Each option can be repeated. Take the values from `data/pre/withheld.json`: `OWNER/NAME` is a
`provenance.repo` of a crewai entry, `TEMPLATE_ID` is the `provenance.path` of an n8n entry, and
`INSTANCE_ID` is the `instance_id` of a sweagent entry. `REGISTRY/NAME` is the server's name in the MCP
registry, which is the one in the `tools/pre_harvest_mcp.py` source list at the position that the number in
the entry's `instance_id` gives. A restricted mcp run keeps the instance id the full run gives a server; a
restricted crewai run numbers its rows from 1.

## Check a rebuilt record and attach its labels

The CrewAI, MCP, and n8n harvesters write unlabeled rows: capability names and spec tokens, no
`minimal_reference`, no `labels`. The SWE-agent harvester derives both from the observed commands.
`tools/pre_attach_withheld.py` pairs each harvested row with its entry in `withheld.json`, hashes the
row's declared capability names and requires them to equal `declared_capability_sha256` (same names, same
order), maps the label hashes back to names, sets `provenance.license` to the declared licence recorded
in `withheld.json`, and compares the SHA-256 of the rebuilt row with `row_sha256`:

```bash
python tools/pre_attach_withheld.py ../catchbench-withheld/n8n.json --output ../catchbench-withheld/n8n.attached.json
```

It prints how many rows are `match` (the same row the benchmark scored), `differs` (the roster is the
same and something else moved), `roster` (the declared capabilities changed, so the labels cannot be
attached), and `missing` (the harvest has no such record), and lists every row that is not a match. After
a single-record harvest add `--only-harvested` to leave out the records you did not fetch; a requested
record that the harvest returned no row for is then not reported, so compare against your request list.
A crewai row is paired by project, path, and capability roster rather than by id, and takes the withheld
record's id.

Attached rows are full records. The `--output` file holds the `differs` rows as well as the `match`
rows, so keep only the `match` rows to score the configurations the paper scored. Saving those in a
new file in `data/pre/` of a clone, such as `data/pre/rebuilt.json`, while keeping the shipped corpora
and both split files as they are, makes `catchbench --task pre` score them with the shipped ones,
and `python tools/emit_pre_release_split.py --check` will then report them. The held-out judge and the
label-judge votes for the withheld records are not published, so the judge row abstains on them and the
paper's PRE tables (`python tools/emit_pre_tables.py --check`, `paper/pre_checks`) cannot be rebuilt from
this page; those tests skip with a pointer here when the records are absent.

## What a rebuild reproduces

Run on 2026-12-21 against the upstream sources as they were that day. A row counts only when the rebuilt
row hashes to `row_sha256` exactly.

Whole-source runs, the four commands of the Re-harvest section:

| Source | Withheld | Hash matches | Differs | Roster changed | Not fetched |
|---|---|---|---|---|---|
| crewai | 232 | 226 | 0 | 0 | 6 |
| mcp | 41 | 5 | 12 | 12 | 12 |
| n8n | 219 | 163 | 24 | 2 | 30 |
| sweagent | 130 | 130 | 0 | 0 | 0 |

- crewai: the 6 not fetched belong to four projects whose pinned commit can no longer be fetched from GitHub
  (the harvest skips a fifth project that holds only shipped records).
- mcp: a `differs` row has the same tools as the record and a newer project commit, because `provenance.commit`
  is the revision the harvest saw and the repositories have moved on. A `roster changed` row has a server whose
  `tools/list` is no longer the one the record holds. 12 were not fetched: 3 servers the registry no longer lists
  as latest and active, 3 that lost their GitHub repository or remote, and 6 whose live `tools/list` answered an
  error (401, 500) or did not answer.
- n8n: `differs` rows are templates edited since the harvest: 20 changed only their spec tokens, and 4 changed
  a tool's type or permission too. The 30 not rebuilt are templates that no longer exist or no longer wire tools to an AI Agent node.
- sweagent: the bucket still serves every trajectory, and every row hashes to its `row_sha256`.

Single-record runs with the options above, scored with `--only-harvested`:

| Source | Requested | Hash matches | Differs | Roster changed | Not fetched |
|---|---|---|---|---|---|
| crewai (4 projects) | 32 | 32 | 0 | 0 | 0 |
| mcp (14 servers) | 14 | 1 | 5 | 4 | 4 |
| n8n (8 templates) | 8 | 7 | 0 | 0 | 1 |
| sweagent (8 trajectories) | 8 | 8 | 0 | 0 | 0 |
