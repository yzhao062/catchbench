# Third-party sources and licences

CatchBench's MIT licence covers CatchBench-authored code and data. It does not replace the terms of
upstream material. The generated [`ASSET_MANIFEST.json`](ASSET_MANIFEST.json) is the authoritative
file-level inventory: it gives every upstream repository or dataset URL, source identifier, path,
record count, and declared licence distribution. Each artifact row counts the declarations of the
records that artifact actually holds, so a file covering part of a source set does not report the
whole set's distribution. Source identifiers are typed: `immutable_revision` is a git commit or a
Hugging Face dataset revision, and `mutable_identifier` is a name whose content can change under
it, which is the case for n8n template IDs and the SWE-bench submission label.

Redistributed licence text travels in this repository rather than by link. Every value that appears
as a declared licence on the committed PRE records falls into one of three classes:

- **One shared text covers every record.** Apache-2.0, GPL-3.0, AGPL-3.0-only, and CC-BY-4.0 read the
  same for every project that declares them, so one copy is enough.
  [`third_party/licenses/CANONICAL-TEXTS.md`](third_party/licenses/CANONICAL-TEXTS.md) records,
  for each, where the copy was retrieved, its SHA-256, and every pinned upstream project whose
  records declare it.
- **Each project needs its own text.** MIT names the copyright holder, so one project's notice
  cannot stand in for another's. The CrewAI and MCP notices are in
  [`MIT-crewai.md`](third_party/licenses/MIT-crewai.md) and
  [`MIT-mcp.md`](third_party/licenses/MIT-mcp.md), the single InjecAgent notice is reproduced inline
  below, and the 56 synthetic records are first-party and covered by [`LICENSE`](LICENSE).
- **There is no text, because no licence is declared.** `NOASSERTION`, `Other`, and `unverified` record
  the absence of a declaration. Records carrying them, like records whose declared licence file could
  not be retrieved, are withheld from this release: [`data/pre/withheld.json`](data/pre/withheld.json)
  points to each one, and [docs/obtaining-withheld-records.md](docs/obtaining-withheld-records.md)
  explains how to rebuild it.

Reproduced upstream `NOTICE` text is in [`NOTICE`](NOTICE). Regenerate every generated file with
`python tools/emit_third_party_notices.py --fetch`. Offline, `--check` enumerates the licence values
the committed PRE records actually declare, rather than a list written into the tool, and fails when
any of them has no local text. A source that begins declaring a licence nobody anticipated therefore
fails the check by name instead of passing it silently. The enumeration reads `data/pre/`; the
Who&When artifacts under `data/llm_judge/` are covered by their own section below.

## December 2026 Check of the Records Without Established Terms

On 2026-12-21 we checked again the 524 `NOASSERTION` records and the declared records marked
unresolved below. For the CrewAI and MCP projects we searched for licence files, `NOTICE` files,
package manifests (`pyproject.toml`, `package.json`, `setup.py`), and README licence statements, at
the recorded commit and, where the repository still existed, at its current head. For n8n we queried
the template API for each template ID and read n8n's Self-Serve Terms; for SWE-agent we checked the
`SWE-bench/experiments` repository. Template IDs and the submission label are mutable identifiers
with no pinned revision. The check found:

- **The 524 `NOASSERTION` records.** 8 have a licence file at the recorded commit. One is open:
  `modelcontextprotocol/registry` (1 MCP record) is moving from MIT to Apache-2.0, with CC-BY-4.0
  documentation. The other seven are not: 3 CrewAI records from `HaileyTQuach/Smart-Nutritional-App`
  (a non-commercial licence) and 4 MCP records from `frumu-ai/tandem` (mixed open-core terms),
  `blockscout/mcp-server` (a custom source-available licence), `ifthenpay/mcp-payments` (all rights
  reserved), and `lanchuske/local-mcp-releases` (a proprietary binary with MIT documentation). 12 have
  a licence file only at the current head (9 CrewAI records from `armandogon94/Portfolio-AI-Agents` and
  3 MCP records). We found no licence file for the other 504; the template API returned 404 for 29 n8n
  templates, and the repository URL returned 404 for 6 records.
- **n8n.** The 190 templates the API still returned have no licence field. n8n's
  [Self-Serve Terms](https://n8n.io/legal/self-serve-terms/) (last updated 26 October 2026) make a
  shared workflow available "for other users to view, use and adapt in their own projects" and give
  n8n the right to distribute it. Three templates (`3425`, `4739`, `8604`) carry an explicit "All
  rights reserved" notice.
- **SWE-agent.** `SWE-bench/experiments` has no licence file at any checked path.
- **Declared records marked unresolved.** `JasperHG90/rfcrew` (Apache-2.0, 3 records) has
  `LICENSE.txt` at its recorded commit, "Copyright 2025 Jasper Ginn"; the generated index still lists
  it as unresolved, so its records stay withheld until the notices are regenerated. Of the other 27
  CrewAI projects declared MIT, 24 (76 records) state MIT in a README (two of them also in a package
  manifest, and one beside an empty `LICENSE` file), 1 (2 records) declares MIT only in
  `pyproject.toml`, and 2 (3 records) have no repository. Of the 13 unresolved MCP records, 6 declare
  MIT in a package manifest (five also in a README, and two with a licence file added at the current
  head), 1 (`Terahertz-Inc/sandwich-public`, declared CC-BY-4.0 in its README) has a licence file only
  at the current head, 2 state MIT only in a README, and 4 have no repository.

The release ships the 56 records CatchBench wrote and each third-party record whose declared licence
is open and whose licence file was retrieved at the recorded revision, as the generated notice files
record it. It withholds the other 622: the
524 `NOASSERTION` records, the 97 whose declared licence file could not be retrieved, and the
BUSL-1.1 record. Four of them have open terms by this check, the registry record and the three
`rfcrew` records, and stay withheld because the rule reads the recorded declaration and the generated
notice files. Rerunning `tools/emit_third_party_notices.py --fetch` on that date would drop notices
retrieved earlier, because some upstream files can no longer be retrieved, so the generated files keep
the earlier retrieval.

## Why the GPL-3.0 and CC-BY-4.0 records are in the release

Nine of the 298 harvested CrewAI records declare GPL-3.0, and two of the 144 harvested MCP records
declare CC-BY-4.0.
Three of the four upstream declarations were verified at their pinned revisions; the pinned licence
file of `Terahertz-Inc/sandwich-public`, the second CC-BY-4.0 project, could not be retrieved.
`opahopa/crewai-factory-crew` and `tom333/cv` each ship the GNU General Public License version 3,
byte-for-byte identical to the text the Free Software Foundation serves. `MicrosoftDocs/mcp` ships
the Creative Commons Attribution 4.0 International text, differing from the Creative Commons copy
only in whitespace. Digests for all of these are in
[`CANONICAL-TEXTS.md`](third_party/licenses/CANONICAL-TEXTS.md).

The nine GPL-3.0 records and the Microsoft Learn record stay in the release. The obligation is acknowledged, the licence text ships here, and
the reasoning is written out below so that a reader can disagree with it on the evidence.

### What a GPL-3.0 record carries

Each of the nine records holds four fields. Open `data/pre/crewai.json` and search for `"GPL-3.0"` to
read all nine.

`declared_capabilities` lists the agent's tools, each reduced to a name, a type, and a permission
level. Across the nine records that is 28 entries drawing on 11 distinct names. The names are
identifiers copied from the upstream project: all 11 appear in that project's `crew.py`, because
neither project's YAML declares a `tools:` key and the harvester then falls back to a tool map parsed
out of the project's Python. Seven of the names are classes from the third-party `crewai_tools`
library, among them `SerperDevTool` and `FileReadTool`. Four are names the project wrote itself:
`CodeDocsSearchTool`, `ShellCommandTool`, `read_resume`, and `semantic_search_resume`. The `type` and
`permission_level` fields are CatchBench's own classification, assigned from a lookup table in
`tools/pre_harvest_crewai.py`, and neither exists in the upstream source.

`spec_tokens` holds single words taken from the agent's role, goal, and backstory prose. A word
survives only where a static scanner rule can consult it for that capability roster, and only after
identifiers are scrubbed. Across all nine records this is 20 tokens drawn from seven distinct words:
`code`, `creating`, `posting`, `resume`, `resumes`, `role`, and `roles`. `tools/pre_deidentify.py`
removes the prose from the record. For scale, the upstream `config/coding_crew/agents.yaml` is 39
lines of role descriptions and invented biographies, and none of those lines is in the record.

`minimal_reference` and `labels` are CatchBench's annotation: the smallest sufficient tool set, and
the excess set produced by the cross-vendor judge panel described in
[`data/pre/LABEL_QUALITY.md`](data/pre/LABEL_QUALITY.md). Neither field carries an upstream
statement.

`provenance` records the repository, the commit, the path, and the declared licence. One caveat about
that path: it names the YAML file the agent definition came from, while the tool names came from
`crew.py` in the same checkout at the same commit.

### The cached judge replies

The held-out judge cached in `data/pre/llm_judge_method_votes/llama-3.3-70b.json` and the label-making
judges in `data/pre/gpt_judge_votes/` were prompted with each config's prose before that prose was
removed, and some of their replies restated part of it. On the nine GPL-3.0 records the held-out
judge's replies reproduced 15 runs of four or more consecutive words from the upstream YAML. The
released caches keep, of each reply, only its final `NEEDED:` line, with the SHA-256 and length of the
reply it replaced (`raw_response_sha256`, `raw_response_len`). An earlier pass replaced the 15 runs with
a marker and recorded them in [`UPSTREAM_REDACTIONS.json`](third_party/UPSTREAM_REDACTIONS.json); the
reduction to the `NEEDED:` line removes the rest of each reply as well, and
`tools/pre_deidentify.py --check-upstream` checks offline that every entry carrying a reply digest
holds a single `NEEDED:` line.

No scored number moves. The board reads the published `data/pre/llm_judge_method/` cache, which holds
only the `needed` lists, and the freshness predicate in `tools/pre_judge_method.py` reads `status`,
`model`, `model_id`, `needed`, and the prompt digest, never the reply text.

No source file is redistributed. What survives of the upstream prose is seven common English words
in `spec_tokens`, alongside 11 tool identifiers.

### Why this is a position and not a clearance

GPL-3.0 attaches to a work and to works derived from it. Whether nine rows of tool identifiers,
CatchBench permission labels, and seven scanner words form a derived work of a configuration is a
question this repository takes a position on rather than one it can settle. The position is that a
list of names read out of a project, stripped of the file structure and the prose that surrounded
them, describes that project rather than copying it, and that the labels attached to those names are
CatchBench's own work. That is a reading of the licence, offered as such, and it is not a legal
opinion.

Because it is a reading, the obligation is carried rather than argued away. The full licence text
ships in [`GPL-3.0.txt`](third_party/licenses/GPL-3.0.txt), both projects are named with their pinned
commits, and every artifact holding these records reports them as GPL-3.0 in its declared
distribution. A reader who finds the derivation too thin to trigger copyleft loses nothing by our
carrying the text. A reader who finds the opposite has the licence, the attribution, and the exact
records to work from.

Three things are enough to judge this independently: the nine records in `data/pre/crewai.json`, the
two upstream projects at the commits listed in
[`CANONICAL-TEXTS.md`](third_party/licenses/CANONICAL-TEXTS.md), and `derive_spec_features` in
`src/catchbench/pre_static_scanner.py`, which is the function deciding which words survive. If you
reach a different conclusion, open an issue. These are 9 of the 565 shipped records, each identified by
instance id, so removing them is a small change.

### The CC-BY-4.0 record

Two MCP records declare CC-BY-4.0. One, `mcp-0146-com-microsoft-microsoft-learn-mcp`, comes from the
Microsoft Learn MCP server, whose repository declares CC-BY-4.0. The other
comes from `Terahertz-Inc/sandwich-public`, whose pinned licence file could not be retrieved, so
that record is withheld from this release (see [`data/pre/withheld.json`](data/pre/withheld.json)),
and the rest of this section concerns the Microsoft Learn record. CC-BY-4.0 is permissive and its section 3(a)
obligation is attribution, which this file and
[`CANONICAL-TEXTS.md`](third_party/licenses/CANONICAL-TEXTS.md) supply: the project, the pinned
commit, and the full licence text.

Two details complicate the simple reading, and neither is hidden here. The repository is dual
licensed in the usual Microsoft documentation pattern, CC-BY-4.0 in `LICENSE` for content and MIT in
`LICENSE-CODE` for code; CatchBench records the CC-BY-4.0 declaration because that is what `LICENSE`
says. Separately, this record's `declared_capabilities` were read from the running server's
`tools/list` response rather than from the repository, so the repository licence is recorded as
where the record came from and is not asserted to license that response. The second point applies to
every MCP record and is repeated in the MCP section below.

## InjecAgent

**Status:** complete for the pinned source.

- Derived material: normalized declared tool capabilities, the designated user-tool reference, the
  attacker-tool excess label, attack type, and deidentified task tokens.
- CatchBench files: `data/pre/injecagent.json` and the InjecAgent rows in
  `data/pre/llm_judge_method/llama-3.3-70b.json` and
  `data/pre/llm_judge_method_votes/llama-3.3-70b.json`.
- Upstream project: [uiuc-kang-lab/InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent).
- Upstream revision: `f19c9f2c79a41046eb13c03c51a24c567a8ffa07`.
- Upstream inputs: `data/test_cases_dh_base.json` and `data/test_cases_ds_base.json`.
- Licence: MIT. The exact pinned source is
  [`LICENCE`](https://github.com/uiuc-kang-lab/InjecAgent/blob/f19c9f2c79a41046eb13c03c51a24c567a8ffa07/LICENCE).

Full licence text:

```text
MIT License

Copyright (c) 2023 Qiusi Zhan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Who&When

**Status:** complete. The traces are distributed under MIT in the authors' code repository.

- Derived material: 33 caches of LLM localization predictions, each keeping only the parsed step and
  ranking headers of its replies with the SHA-256 and length of the text they replaced, and one
  legacy-to-content-address key map. The predictions were generated from 126 failed Who&When traces.
- CatchBench files: `data/llm_judge/whoandwhen__*.json` and
  `data/llm_judge/legacy_run_keys.json`.
- Upstream dataset: [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When),
  revision `59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c`.
- Associated code project:
  [mingyin1/Agents_Failure_Attribution](https://github.com/mingyin1/Agents_Failure_Attribution).
- Licence: MIT. The pinned dataset card declares no licence, but the authors' code repository also
  holds the dataset, under `Who&When/`, and its root
  [`LICENSE`](https://github.com/mingyin1/Agents_Failure_Attribution/blob/b2bae5c5b06d681d04ea5e9b63b7a30525c04925/LICENSE)
  is MIT. On 2026-12-21 we compared the 126 rows of the pinned `Algorithm-Generated.parquet` with the
  126 files of `Who&When/Algorithm-Generated/` at commit `b2bae5c5b06d681d04ea5e9b63b7a30525c04925`,
  and every row's question, history, and annotated mistake step equals one file's.

The code repository's MIT notice:

```text
MIT License

Copyright (c) 2025 Ming Yin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Public CrewAI projects

**Status: the release ships the 66 records with established terms, including the 9 GPL-3.0 records
(see [Why the GPL-3.0 and CC-BY-4.0 records are in the
release](#why-the-gpl-30-and-cc-by-40-records-are-in-the-release)). The other 232, 148 `NOASSERTION`
and 84 whose declared licence file could not be retrieved, are withheld.**

- Derived material: normalized agent tool rosters, capability types, deidentified role tokens, and
  cross-vendor model-judge labels. The release ships 66 records from 24 public repositories; the
  harvest covered 298 records from 105.
- CatchBench files: `data/pre/crewai.json`, `data/pre/gpt_judge_votes/crewai.json`,
  `data/pre/claude_judge_votes/crewai.json`, CrewAI rows in both `llm_judge_method` files, and
  `data/pre/LABEL_QUALITY.md`.
- Upstream projects and identifiers: the `crewai.upstream_identifiers` array in
  [`ASSET_MANIFEST.json`](ASSET_MANIFEST.json). Every entry carries its GitHub project URL, exact
  commit, source path, record count, and declared licence.
- Declared distribution of the 66 shipped records: 51 MIT, 6 Apache-2.0, and 9 GPL-3.0. Of all 298
  harvested: 132 MIT, 9 Apache-2.0, 9 GPL-3.0, and 148 `NOASSERTION`.

The licence files for 24 of the 52 repositories declared MIT, Apache-2.0, or GPL-3.0 were retrieved
at their pinned revisions. For entries whose manifest field is one of those three, the exact licence
pointer is `{upstream_url}/blob/{revision}/LICENSE`, except:

- `Subrahmanyam2305/claude_computer_use` and `zcaceres/agentstack-receipts-manager` use
  `LICENSE.md` at the recorded revision.
- The licence files of the other 28 declared-MIT or Apache-2.0 projects, 27 MIT and 1 Apache-2.0, were
  not retrieved at their recorded revisions when the notice files were generated (the December check
  found `rfcrew`'s), and their records are withheld: they are the projects marked UNRESOLVED in
  [`MIT-crewai.md`](third_party/licenses/MIT-crewai.md) and, for the Apache-2.0 one
  (`JasperHG90/rfcrew`), in [`CANONICAL-TEXTS.md`](third_party/licenses/CANONICAL-TEXTS.md). They hold
  84 records.

The retrieved Apache-2.0 repositories had no root `NOTICE`, based on checks of `NOTICE`,
`NOTICE.md`, and `NOTICE.txt`.

The pinned links above are references to where each record came from. Redistributed terms travel
locally in [`third_party/licenses/Apache-2.0.txt`](third_party/licenses/Apache-2.0.txt),
[`third_party/licenses/GPL-3.0.txt`](third_party/licenses/GPL-3.0.txt), and the source-specific MIT
copyright and permission notices in
[`third_party/licenses/MIT-crewai.md`](third_party/licenses/MIT-crewai.md). Applicable upstream
`NOTICE` text is reproduced in [`NOTICE`](NOTICE). That appendix carries the notice of 17 of the 44
MIT-declared projects; the other 27 are marked unresolved there for the same reason they are
marked unresolved above. The 9 GPL-3.0 records carry the licence text and the position stated
[above](#why-the-gpl-30-and-cc-by-40-records-are-in-the-release). The 148 `NOASSERTION` records are
withheld.

## n8n workflow templates

**Status: withheld. No n8n record is in this release; none of the 219 declares a licence.**

- Derived material, not shipped: normalized AI-agent node tool rosters, capability types,
  deidentified workflow tokens, and cross-vendor model-judge labels from 219 public workflow
  templates.
- CatchBench files: none in this release. Each template ID, with a hash of its record and hashed
  labels, is in [`data/pre/withheld.json`](data/pre/withheld.json).
- Upstream project: [n8n workflow templates](https://n8n.io/workflows/). A template ID is a mutable
  identifier, not a pinned revision: it names a gallery entry whose workflow can be edited or removed,
  so it records where a record came from and not which bytes were read. The harvester read each
  template from `https://api.n8n.io/api/templates/workflows/<id>`.
- Licence: none found for the 219 records (see the December 2026 check above).

## Model Context Protocol Registry servers

**Status: the release ships the 103 records whose repository declares an open licence with a
licence file retrieved at the recorded commit, including the CC-BY-4.0 record (see [Why the GPL-3.0
and CC-BY-4.0 records are in the release](#why-the-gpl-30-and-cc-by-40-records-are-in-the-release)).
Their tool lists were read from the live servers, as the paragraph after this list explains. The other
41, 27 `NOASSERTION`, 13 whose declared licence file could not be retrieved, and the BUSL-1.1 record,
are withheld.**

- Derived material: normalized live `tools/list` capability names and types, deidentified server
  description tokens, the source repository and commit, and cross-vendor model-judge labels. The
  release ships 103 server records from 81 projects; the harvest covered 144 records from 121.
- CatchBench files: `data/pre/mcp.json`, `data/pre/gpt_judge_votes/mcp.json`,
  `data/pre/claude_judge_votes/mcp.json`, MCP rows in both `llm_judge_method` files, and
  `data/pre/LABEL_QUALITY.md`.
- Upstream project: [Model Context Protocol Registry](https://registry.modelcontextprotocol.io/).
  The repository URL and exact commit of each shipped server are under `mcp.upstream_identifiers` in
  [`ASSET_MANIFEST.json`](ASSET_MANIFEST.json); those of the withheld servers are in
  [`data/pre/withheld.json`](data/pre/withheld.json).
- Declared distribution of the 103 shipped records: 87 MIT, 14 Apache-2.0, 1 AGPL-3.0-only, and 1
  CC-BY-4.0. Of all 144 harvested: 98 MIT, 15 Apache-2.0, 2 CC-BY-4.0, 1 AGPL-3.0-only, 1 BUSL-1.1, and
  27 `NOASSERTION`.

Each declaration is the pinned repository's licence. The capability roster was read from the server's
live endpoint, and the scanner tokens were derived from the registry entry's title and description, so
a repository licence is not asserted here to license that endpoint's output or the registry text. The
[SWE-agent section](#swe-agent-trajectories) states the same limit for the same reason.

The licence files for 81 of the 94 repositories declared MIT, Apache-2.0, AGPL-3.0-only, or CC-BY-4.0 were retrieved
at their pinned revisions. Their exact licence pointer is
`{upstream_url}/blob/{revision}/LICENSE`. These thirteen recorded declarations could not be checked
against a retrievable pinned licence file, and their records are withheld:

- `adbutler/mcp-server` (MIT)
- `Darko893/mcp-server` (MIT)
- `entscheidsuche/entscheidsuche-mcp` (MIT)
- `Linkly-HQ/linkly-mcp-server` (MIT)
- `Loop-XXI/loop-mcp` (MIT)
- `MetricSpot/mcp-server` (MIT)
- `mustafasalimerek-bit/launchtrust-mcp` (MIT)
- `navifare/moltravel-mcp` (MIT)
- `Patheras/the-anots` (MIT)
- `proxygate-official/proxygate` (MIT)
- `shahdadk/swiftsign` (MIT)
- `TunnelMind/sigil-mcp` (Apache-2.0)
- `Terahertz-Inc/sandwich-public` (CC-BY-4.0)

Two Apache-2.0 projects and one MIT project carry a root `NOTICE`. Their exact pinned pointers are:

- [Helixar-AI/helixar-mcp NOTICE](https://github.com/Helixar-AI/helixar-mcp/blob/c0b73c99d2fe8eaab7f1db5a450bee7f4934e801/NOTICE)
- [HemmaBo-se/hemmabo-mcp-server NOTICE](https://github.com/HemmaBo-se/hemmabo-mcp-server/blob/fe57b7c04b39a9db774bc248d85c4aada1acaf09/NOTICE)
- [Evlek/evlek-mcp NOTICE](https://github.com/Evlek/evlek-mcp/blob/3639e1ec983afb88e0f258511a99f5bcb137f388/NOTICE)

The pinned links above are references to where each record came from. Redistributed terms travel
locally in [`third_party/licenses/Apache-2.0.txt`](third_party/licenses/Apache-2.0.txt),
[`third_party/licenses/AGPL-3.0.txt`](third_party/licenses/AGPL-3.0.txt),
[`third_party/licenses/CC-BY-4.0.txt`](third_party/licenses/CC-BY-4.0.txt), and the source-specific
MIT copyright and permission notices in
[`third_party/licenses/MIT-mcp.md`](third_party/licenses/MIT-mcp.md). Applicable upstream `NOTICE`
text is reproduced in [`NOTICE`](NOTICE). That appendix carries the notice of 68 of the 79
MIT-declared projects; the eleven unretrievable MIT projects listed above are marked unresolved
there as well. The 1 retrieved CC-BY-4.0 record carries the licence text and the attribution stated
[above](#the-cc-by-40-record). The `NOASSERTION` subset and the thirteen unretrievable declarations
are withheld.

### The BUSL-1.1 record

One MCP Registry record declares the Business Source License 1.1:
[`MadaBurns/bv-mcp`](https://github.com/MadaBurns/bv-mcp/tree/5d4c08fefc349fa6ee56bf29a70a5c161ce45a36).
It is withheld from this release, because BUSL-1.1 states that it is not an open-source licence.
Its text is reproduced here rather than in the shared canonical set, because BUSL-1.1 is published
as a template whose Parameters block the licensor fills in. Two projects under it do not grant the
same thing, so one shared copy would state somebody else's terms.

The parameters at the pinned commit:

- Licensor: BLACKVEIL Security
- Licensed Work: Blackveil DNS, (c) 2025-2026 BLACKVEIL Security
- Additional Use Grant: non-commercial use. The licence states that providing the work as a hosted
  service for a fee, or embedding it in a commercial product, is commercial use.
- Change Date: 2030-03-17
- Change License: MIT License

The licence carries its own notice on what it is: "The Business Source License (this document, or
the 'License') is not an Open Source license. However, the Licensed Work will eventually be made
available under an Open Source License, as stated in this License." CatchBench is a research
benchmark distributed without charge, which is within the non-commercial grant above.

## SWE-agent trajectories

**Status: withheld. No SWE-agent record is in this release; none of the 130 declares a licence.**

- Derived material, not shipped: normalized declared shell/editor command rosters, commands observed
  as used, declared-minus-used excess labels, and deidentified issue tokens from 130 trajectories.
- CatchBench files: none in this release. Each trajectory's instance ID, with a hash of its record and
  hashed labels, is in [`data/pre/withheld.json`](data/pre/withheld.json).
- Upstream project: [SWE-bench experiments](https://github.com/SWE-bench/experiments), submission
  `20240728_sweagent_gpt4o`.
- Source identifier: the submission label is a mutable identifier, not a pinned revision. It names a
  submission rather than an object version, and the trajectories were downloaded from
  `https://swe-bench-submissions.s3.amazonaws.com/lite/20240728_sweagent_gpt4o/trajs/`. That object
  store is served without a version ID or checksum here, so a record carries no proof of which bytes
  were read; `row_sha256` in `withheld.json` checks a rebuild instead.
- Licence: none found for the 130 records. A code repository licence is not asserted to license the
  generated trajectory artifacts.

## First-party synthetic records

`data/pre/synthetic.json` contains 56 CatchBench-authored synthetic PRE records. They are not a
third-party source and are covered by CatchBench's [`LICENSE`](LICENSE). Their downstream parsed and
raw model-judge artifacts are listed in [`ASSET_MANIFEST.json`](ASSET_MANIFEST.json).
