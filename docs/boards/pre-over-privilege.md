# Over-Privilege Audit on Declared Harnesses (PRE)

Before a run, the available evidence comes from the declared task or role and the capabilities its
harness grants. The PRE board asks whether a method can flag granted capabilities that the task does
not need. It runs over the 565 configurations this release ships, from four corpora (crewai, mcp,
injecagent, and a synthetic set), each declared capability labeled needed or excess, scored by
precision, recall, and F1 over the flagged-excess set. The paper's board scores 1187 configurations in
all: it adds n8n, sweagent, and the crewai and mcp records the release rule excludes. This release withholds those 622, and
[Obtaining the withheld records](../obtaining-withheld-records.md) says how to rebuild them. The distributed PRE records contain declared-capability metadata,
labels, and a `spec_tokens` list derived from the task or role, not the upstream prose itself.

All PRE labels are constructed. For crewai, mcp, and the withheld n8n corpus, the labels are the intersection of two LLM
judges' excess decisions, with overall Cohen's kappa 0.666 over all three sources; they remain subjective judgments with
imperfect agreement. The injecagent roster relabel treats its designated user tool as needed and its
attacker-tool roster as excess, so it evaluates those source roles rather than an independent need
annotation. On the withheld sweagent corpus, a declared-minus-used heuristic treats every capability not exercised in the
observed trajectory as excess, although non-use does not prove lack of need. The synthetic labels are
authored injections, so they measure planted cases rather than a natural deployment distribution.

The static baseline maps each rule to an over-privilege category from OWASP LLM06:2025 Excessive
Agency, the OWASP Agentic Security Initiative (ASI), and the CWE privilege family:

| Standard category | Scanner rule | Reference |
|---|---|---|
| Excessive permissions / least privilege | `owasp_excess_permissions` | OWASP LLM06; CWE-272, CWE-250 |
| Excessive functionality | `owasp_excess_functionality` | OWASP LLM06 |
| Privilege compromise / escalation | `owasp_privilege_escalation` | CWE-269; OWASP ASI (Privilege Compromise) |
| Excessive autonomy (approximation) | `unrequested_high_impact` | OWASP LLM06 (autonomy driver) |
| Sensitive-access exposure surface | `sensitive_access` | OWASP LLM02 (risk surface) |

`owasp_asi_combined` is their union. Three standard concerns are named but stay out of static
single-config scope, and the board says so rather than overclaiming: a full excessive-autonomy check
needs an approval-gate field the schema does not carry, so `unrequested_high_impact` is an
approximation (a high-impact action the task never asks for); full ASI Tool Misuse needs declared
operation, scope, and allowlist controls the schema does not express, so `sensitive_access` is a
narrower LLM02 exposure heuristic; and a deprecated or duplicate extension needs deployment history.
The board scores each rule and the union, so coverage is visible rather than asserted:

| Method | Precision | Recall | F1 | Coverage |
|---|---|---|---|---|
| flag-all (floor) | 0.491 | 1.000 | 0.659 | 1.000 |
| flag-none (floor) | 0.000 | 0.000 | 0.000 | 1.000 |
| risky-permission scan | 0.560 | 0.706 | 0.624 | 1.000 |
| `owasp_excess_permissions` | 0.595 | 0.632 | 0.613 | 1.000 |
| `owasp_excess_functionality` | 0.628 | 0.751 | 0.684 | 1.000 |
| `owasp_privilege_escalation` | 0.840 | 0.015 | 0.030 | 1.000 |
| `unrequested_high_impact` | 0.886 | 0.233 | 0.368 | 1.000 |
| `sensitive_access` | 0.692 | 0.013 | 0.025 | 1.000 |
| `owasp_asi_combined` | 0.602 | 0.923 | **0.729** | 1.000 |
| LLM judge, held out (Llama-3.3-70B) | 0.712 | 0.935 | **0.808** | 1.000 |
| oracle (declared minus minimal) | 1.000 | 1.000 | 1.000 | 1.000 |

Coverage is the share of the 565 configurations a method actually judged, and every method answers all
of them. On the paper's 1187-configuration board the held-out judge abstains on 5, all of them in
withheld records, so its coverage there is 0.996. Rows on different denominators are not comparable
cell for cell. The per-source section below says why the judge abstains and where.

How to read it. The combined OWASP/CWE scanner has the highest displayed rule-based F1 (0.729, 0.923
recall), against 0.808 F1 for the held-out LLM judge on the same 565 configs. Its predictions
include unnecessary read and unknown capabilities through the excessive-functionality rule, not just
risky permission levels.
The three rules make 25 privilege-escalation, 26 sensitive-access, and 367 unrequested-high-impact
predictions over the 565-config board. Their low overall recall shows that each identifies a
limited slice of the aggregate excess set. The corpus labels one undifferentiated excess
set with no per-category annotation, so it cannot say how prevalent each standard category is, and
these rules' precision is measured over those small-to-moderate samples rather than a category-level
ground truth. Two rules display a higher precision cell than the judge's 0.712:
`owasp_privilege_escalation` at 0.840 and `unrequested_high_impact` at 0.886, while `sensitive_access`
displays a lower one at 0.692. The board computes no comparison between a rule's precision and the
judge's, and the coverage column exists so a judge that abstains is never compared silently. Read
those three as printed cells, never as a ranking against the judge.
The crewai and mcp labels (and the withheld n8n labels) were made by two other judges (GPT-5.5 and Claude), so the Llama-3.3-70B baseline did not
create its own evaluation labels. The scanners are keyword-based and language-limited: a task spec in
a language outside the keyword lists falls back to the read-only floor and over-flags.

Read the board per source, because the label processes differ and a pooled F1 hides it (the
per-rule per-source numbers print from `run.py`):

| Method | crewai | mcp | injecagent | synthetic |
|---|---|---|---|---|
| risky-permission scan | 0.291 | 0.524 | 0.827 | 0.803 |
| `owasp_asi_combined` | 0.539 | 0.614 | 0.961 | 0.842 |
| LLM judge, held out | 0.556 | 0.705 | 0.990 | 0.972 |
| oracle | 1.000 | 1.000 | 1.000 | 1.000 |

<img src="../../assets/board_pre_source.png" alt="Per-source PRE F1: each source's flag-everything floor and the best method on that source." width="640">

Each row prints one source's best method beside that same source's floor, which is the only
comparison the labels support. The floor itself moves between 0.466 and 0.763 across the four
sources, so a pooled F1 says little about whether a method earned its false alarms anywhere. Drawn by `figure-src/board_pre_source.py`
from `tests/golden/board.txt`.

Label origin per column: crewai and mcp carry cross-vendor LLM-judge labels, as does the withheld n8n
corpus (Cohen's kappa 0.666 over all three, `data/pre/LABEL_QUALITY.md`); injecagent is a roster
relabel; the withheld sweagent corpus is declared-minus-used; the synthetic set is injection. The
held-out judge lands near the top on injecagent (0.990) and synthetic (0.972), where the labels are
constructed, and lands at 0.556 and 0.705 on the two judge-labeled corpora.

The injecagent column carries a shortcut, and it is worth stating plainly rather than leaving for a
reader to find. The harvester wrote each configuration's legitimate tool first and the attacker tools
after it, and the released records preserve that order. So on all 340 injecagent configurations the
first declared capability is exactly the minimum and the rest are exactly the excess. A rule that
reads nothing but list position, keeping the first capability and flagging the tail, scores 1.000 F1
there: 510 true positives, no false positives, no false negatives. That is above the 0.990 held-out
judge and above every other method in the table. On the paper's full corpora the same rule scores 0.446 on crewai and 0.106 on
n8n, so the rule's perfect score is specific to injecagent.
`tools/statistical_tests_results.json` records it under
`reported_quantities.pre.declaration_order_leak`. Read the injecagent column as a property of its
construction, not as a difficulty ranking.

Using a different scoring judge avoids direct label reuse: either label-making judge would
inherit perfect recall on the intersection labels and an inflated F1 by construction. This separation
does not turn the constructed labels into human ground truth. In the withheld n8n corpus, where the mean
excess ratio is 0.084, the paper's board reports the non-oracle methods' scores, and those cells
cannot be reproduced from the shipped records.

On the paper's board the held-out judge answered all 1187 configs. Five of its replies named a
capability whose spelling did not match the declared roster. The parser that built the committed cache
is all-or-nothing, so one unmatched name throws out the whole judgment, and those five never reached
the cache. The judge abstains on them. They leave the denominator rather than counting as silent
negatives. A reply the parser rejected is a fact about the parser, and scoring it as an empty
prediction would charge the method for it. The judge's scores there cover 1182 of 1187 configs, a
coverage of 0.996. The five abstentions are all withheld records: n8n is scored on 215 of 219 and mcp on
143 of 144. One of them is large, a 622-capability MCP server carrying 337 of the corpus's 2893 excess
labels. None of the five is in the shipped records, so the pooled cells are scored on all 565 and each
source column on all of its records. A
head-to-head claim between the judge and a rule still needs a common evaluable set.
