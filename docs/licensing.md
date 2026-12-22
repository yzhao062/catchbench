# Data and Generated-Artifact Licensing

The repository's MIT `LICENSE` covers CatchBench-authored code and the 56 authored synthetic PRE
records. It is not a blanket licence for derived third-party records or cached model output. The
release ships 565 PRE records: the 56 synthetic records and the 509 third-party records whose declared
licence is open and whose licence file was retrieved at the recorded revision (478 MIT, 20 Apache-2.0,
9 GPL-3.0, 1 AGPL-3.0-only, and 1 CC-BY-4.0). Of the 1187 records the paper scores, 622 are withheld: 524 declare no licence, 97
declare one that the notice files mark unresolved, and 1 declares BUSL-1.1.
[Obtaining the Withheld Records](obtaining-withheld-records.md) explains how to rebuild them.

The 524 `NOASSERTION` records were checked on 2026-08-21 and again on 2026-12-21. Every n8n and
SWE-agent record is among them: `SWE-bench/experiments` carries no licence file and states no
submitter terms, and n8n's terms let other users view, use, and adapt a shared template while giving
the distribution right to n8n. The August check also found a licence stated in a README or package
manifest for 106 CrewAI and MCP records then recorded as `NOASSERTION`, and those records now declare
it. [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md) records the December check.

The GPL-3.0, AGPL-3.0-only, and CC-BY-4.0 records stay in the release and ship their licence texts in
[`third_party/licenses/`](../third_party/licenses/). The BUSL-1.1 record is withheld, because BUSL-1.1
states that it is not an open-source licence; its notice stays inline in
[THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md#the-busl-11-record).
[THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md#why-the-gpl-30-and-cc-by-40-records-are-in-the-release)
sets out exactly what those records carry and why, so a reader can judge the position rather than
take it. Every licence value the shipped records declare is carried as local text, the
non-declarations appear only on the withheld pointers, and
[`tools/emit_third_party_notices.py --check`](../tools/emit_third_party_notices.py) enumerates the
declared values rather than a fixed list, so a source declaring something unanticipated fails the
check instead of passing it.

The Who&When traces behind the predictions are MIT-licensed: the pinned dataset card declares no
licence, but the authors' MIT-licensed code repository holds the same traces
([THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md#whowhen) gives the comparison). Neither the
SWE-Gym nor the tau-bench trajectory card declares a licence, and the release does not redistribute
those trajectories: the POST and LIVE boards download them from Hugging Face at their pinned revisions,
and the release holds only run identifiers and CatchBench's own scores. Exact artifact paths, source
identifiers, and declared distributions are in [`ASSET_MANIFEST.json`](../ASSET_MANIFEST.json). Reproduced notices, local third-party licence texts,
source links, and clearly marked unresolved blocks are in [`NOTICE`](../NOTICE) and
[`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).
