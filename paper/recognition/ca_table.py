"""Recognition at the moment of the mistake over the 11 cached Who&When step-by-step LLM judges (Table 29 counts).

    python -m paper.recognition.ca_table

Classifies each judge's first alert on each of the 126 failed runs (before, at, or after the decisive step, no
alert, or unclear) from the cached step-by-step logs without a model call, evaluates the leave-one-out modal-position
reader in the same terms, and writes ``ca_table.csv`` and ``ca_examples.md`` to ``$CATCHBENCH_RECOGNITION_OUT``
(default ``paper/recognition/results``). The released logs keep only the step headers of each reply, so a final
reply's text is not there to separate "no alert" from "unclear"; the recognition counts, the step-by-step and
all-at-once Top-1, and the sum of those two categories are the paper's.
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from catchbench.llm_judge import (
    LLMJudgeLocalization,
    _parse_step_answer,
    load_cache,
    load_judge_runs,
    run_key,
)
from catchbench.post import PostLocalization

OUT_DIR = os.environ.get("CATCHBENCH_RECOGNITION_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))

MODELS: Tuple[str, ...] = (
    "claude-opus-4.8",
    "deepseek-r1",
    "gemini",
    "gemma-3-12b",
    "gpt-5.4",
    "gpt-5.5",
    "gpt-oss-20b",
    "llama-3.3-70b",
    "mistral-small",
    "nova-micro",
    "qwen3-32b",
)

CATEGORIES: Tuple[str, ...] = (
    "fired_before_tstar",
    "fired_at_tstar",
    "fired_after_tstar",
    "no_fire",
    "ambiguous",
)

HEADER_RE = re.compile(r"(?:^|\n)\[0\.\.(\d+)\] ")
ANY_BRACKET_RE = re.compile(r"\[0\.\.(\d+)\]")
PREVIEW_LIMIT = 120


def parse_sbs_log(raw: str, n_steps: int) -> Tuple[List[int], str]:
    """Parse `[0..i] ` entry headers by pattern (not physical lines) and return
    (header_indices, final_reply_after_last_header).
    """
    matches = list(HEADER_RE.finditer(raw))
    all_tags = list(ANY_BRACKET_RE.finditer(raw))
    if len(matches) != len(all_tags):
        raise ValueError(
            f"Found {len(all_tags)} '[0..i]' tags but {len(matches)} entry headers"
        )
    if not matches:
        raise ValueError("No '[0..i] ' entry headers found in raw log")
    headers = [int(m.group(1)) for m in matches]
    if headers != list(range(len(headers))):
        raise ValueError(f"Non-sequential headers: {headers}")
    if headers[-1] >= n_steps:
        raise ValueError(f"Header {headers[-1]} out of range for n_steps={n_steps}")
    final_reply = raw[matches[-1].end():]
    return headers, final_reply


def classify_sbs_run(run_idx: int, run: dict, pred: dict) -> Dict[str, Any]:
    """Classify one cached step-by-step prediction according to C-a rules."""
    n_steps = len(run["steps"])
    last_step = n_steps - 1
    t_star = run["mistake"]
    top = pred["top"]
    raw = pred["raw"]

    headers, final_reply = parse_sbs_log(raw, n_steps)
    max_hdr = headers[-1]
    if top is None or not (0 <= top <= max_hdr):
        raise ValueError(f"Unexpected top={top!r} with max_hdr={max_hdr}")

    parsed_final: Optional[int] = None
    if max_hdr < last_step:
        proved_fire = True
        firing_prefix: Optional[int] = max_hdr
        rule_branch = "max_hdr < last_step"
    elif top < last_step:
        proved_fire = True
        firing_prefix = last_step
        rule_branch = "max_hdr == last_step and top < last_step"
    else:
        # max_hdr == last_step and top == last_step
        if len(final_reply) < PREVIEW_LIMIT:
            parsed_final = _parse_step_answer(final_reply, last_step)
            if isinstance(parsed_final, int):
                proved_fire = True
                firing_prefix = last_step
                rule_branch = "last_prefix_short_parsed_index"
            else:
                proved_fire = False
                firing_prefix = None
                category = "no_fire"
                rule_branch = "last_prefix_short_no_fire"
        else:
            proved_fire = False
            firing_prefix = None
            category = "ambiguous"
            rule_branch = "last_prefix_truncated_ambiguous"

    if proved_fire:
        assert firing_prefix is not None
        if firing_prefix < t_star:
            category = "fired_before_tstar"
        elif firing_prefix == t_star:
            category = "fired_at_tstar"
        else:
            category = "fired_after_tstar"

    recognition_at_time = bool(
        proved_fire and firing_prefix == t_star and top == t_star
    )
    ambiguous_tstar_last = bool(category == "ambiguous" and t_star == last_step)

    return {
        "run_idx": run_idx,
        "key": run_key(run),
        "n_steps": n_steps,
        "last_step": last_step,
        "t_star": t_star,
        "headers": headers,
        "max_hdr": max_hdr,
        "n_physical_lines": len(raw.splitlines()),
        "top": top,
        "final_reply": final_reply,
        "final_reply_len": len(final_reply),
        "parsed_final": parsed_final,
        "proved_fire": proved_fire,
        "firing_prefix": firing_prefix,
        "category": category,
        "rule_branch": rule_branch,
        "recognition_at_time": recognition_at_time,
        "ambiguous_tstar_last": ambiguous_tstar_last,
        "raw": raw,
    }


def evaluate_trivial_modal_reader(runs: List[dict]) -> Tuple[Dict[str, Any], Counter]:
    """Leave-one-out online modal-position trivial reader.

    For each run, finds the modal t* among the other n-1 runs, fires when that
    step arrives (if step_idx < len(steps)) and names it, and misses runs that
    end earlier (counted as no_fire, not ambiguous).
    """
    counts = {cat: 0 for cat in CATEGORIES}
    recog = 0
    mode_counts: Counter = Counter()

    for i, run in enumerate(runs):
        other_counts = Counter(
            r["mistake"] for j, r in enumerate(runs) if j != i
        )
        top_freq = max(other_counts.values())
        modal_t = min(step for step, cnt in other_counts.items() if cnt == top_freq)
        mode_counts[modal_t] += 1

        n_steps = len(run["steps"])
        t_star = run["mistake"]
        if modal_t >= n_steps:
            counts["no_fire"] += 1
            continue

        firing_prefix = modal_t
        top = modal_t
        if firing_prefix < t_star:
            counts["fired_before_tstar"] += 1
        elif firing_prefix == t_star:
            counts["fired_at_tstar"] += 1
            if top == t_star:
                recog += 1
        else:
            counts["fired_after_tstar"] += 1

    total = sum(counts.values())
    assert total == len(runs), f"Expected {len(runs)}, got {total}"
    row = {
        "judge": "trivial-modal-pos",
        "n_runs": len(runs),
        **counts,
        "sum_categories": total,
        "recognition_count": recog,
        "recognition_rate": f"{recog / len(runs):.6f}",
        "ambiguous_tstar_last_width": 0,
        "step_by_step_top1_count": "",
        "step_by_step_top1_rate": "",
        "all_at_once_top1_count": "",
        "all_at_once_top1_rate": "",
    }
    return row, mode_counts


def pick_three_examples(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Select three example runs for one judge, one per category where available."""
    by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for rec in records:
        by_cat[rec["category"]].append(rec)

    def _prefer_multiline_or_interesting(cat: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if cat == "ambiguous":
            for it in items:
                if it["ambiguous_tstar_last"]:
                    return it
        if cat == "fired_at_tstar":
            for it in items:
                if it["recognition_at_time"] and it["n_physical_lines"] > len(it["headers"]):
                    return it
            for it in items:
                if it["recognition_at_time"]:
                    return it
        for it in items:
            if it["n_physical_lines"] > len(it["headers"]):
                return it
        return items[0]

    # Prefer showing rare/diagnostic categories first when >3 categories exist,
    # while still drawing at most one per category as long as >=3 categories exist.
    priority_order = [
        "ambiguous",
        "no_fire",
        "fired_at_tstar",
        "fired_before_tstar",
        "fired_after_tstar",
    ]
    chosen: List[Dict[str, Any]] = []
    chosen_keys = set()
    for cat in priority_order:
        if len(chosen) == 3:
            break
        if by_cat[cat]:
            ex = _prefer_multiline_or_interesting(cat, by_cat[cat])
            chosen.append(ex)
            chosen_keys.add(ex["key"])

    # If fewer than 3 categories exist (e.g., nova-micro has 2), fill up to 3,
    # preferring multi-header or multi-line examples.
    if len(chosen) < 3:
        remaining = [r for r in records if r["key"] not in chosen_keys]
        remaining.sort(
            key=lambda r: (
                -(len(r["headers"]) > 1),
                -(r["n_physical_lines"] > len(r["headers"])),
                r["run_idx"],
            )
        )
        for rec in remaining:
            if len(chosen) == 3:
                break
            chosen.append(rec)
            chosen_keys.add(rec["key"])

    return chosen


def write_examples_md(
    path: str, all_examples: List[Tuple[str, List[Dict[str, Any]]]]
) -> None:
    lines: List[str] = [
        "# E1-C C-a Parsed Header Examples",
        "",
        "Three example runs per cached step-by-step judge (one per category where available) "
        "showing parsed `[0..i]` headers (matched by regex `(?:^|\\n)\\[0\\.\\.(\\d+)\\] `, "
        "not physical lines), cached `top`, final reply handling, and assigned C-a category.",
        "",
    ]
    for model, examples in all_examples:
        lines.append(f"## {model}")
        lines.append("")
        for idx, ex in enumerate(examples, 1):
            lines.append(f"### Example {idx}: `{ex['category']}` (`{ex['key'][:19]}...`)")
            lines.append("")
            lines.append(f"- **Run index / key**: `{ex['run_idx']}` / `{ex['key']}`")
            lines.append(
                f"- **Steps / last step / t\\***: `n_steps={ex['n_steps']}`, "
                f"`last_step={ex['last_step']}`, `t*={ex['t_star']}`"
            )
            lines.append(
                f"- **Parsed headers**: `{ex['headers']}` "
                f"(`max_hdr={ex['max_hdr']}`, {len(ex['headers'])} entries across "
                f"{ex['n_physical_lines']} physical lines)"
            )
            lines.append(
                f"- **Cached `top`**: `{ex['top']}` | **Rule branch**: `{ex['rule_branch']}`"
            )
            if ex["rule_branch"].startswith("last_prefix_short"):
                final_desc = (
                    f"`len={ex['final_reply_len']} < 120`, "
                    f"`_parse_step_answer={ex['parsed_final']}`"
                )
            elif ex["rule_branch"] == "last_prefix_truncated_ambiguous":
                final_desc = (
                    f"`len={ex['final_reply_len']} >= 120` (cut off -> ambiguous)"
                )
            else:
                final_desc = (
                    f"`len={ex['final_reply_len']}` "
                    f"(parser not needed; proved by `{ex['rule_branch']}`)"
                )
            lines.append(f"- **Final entry preview**: {final_desc}")
            lines.append(
                f"- **Result**: `category={ex['category']}`, "
                f"`firing_prefix={ex['firing_prefix']}`, "
                f"`recognition_at_time={ex['recognition_at_time']}`, "
                f"`ambiguous_tstar_last={ex['ambiguous_tstar_last']}`"
            )
            lines.append("")
            lines.append("```text")
            lines.append(ex["raw"])
            lines.append("```")
            lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    runs = load_judge_runs()
    n_runs = len(runs)
    assert n_runs == 126, f"Expected 126 runs, got {n_runs}"
    task = PostLocalization()

    rows: List[Dict[str, Any]] = []
    all_examples: List[Tuple[str, List[Dict[str, Any]]]] = []

    print(
        f"{'judge':18s} | {'bef':>3s} {'at':>3s} {'aft':>3s} {'no':>3s} {'amb':>3s} "
        f"| {'sum':>3s} | {'recog':>5s} {'width':>5s} | {'sbs_t1':>6s} | {'aao_t1':>6s}"
    )
    print("-" * 86)

    for model in MODELS:
        sbs_cache = load_cache("step_by_step", model)
        aao_cache = load_cache("all_at_once", model)
        assert sbs_cache is not None and aao_cache is not None
        sbs_preds = sbs_cache["predictions"]
        aao_preds = aao_cache["predictions"]

        sbs_eval_top1 = LLMJudgeLocalization("step_by_step", model).evaluate(task)["top1"]
        aao_eval_top1 = LLMJudgeLocalization("all_at_once", model).evaluate(task)["top1"]

        records = [
            classify_sbs_run(i, r, sbs_preds[run_key(r)])
            for i, r in enumerate(runs)
        ]

        counts = Counter(rec["category"] for rec in records)
        cat_counts = {cat: counts.get(cat, 0) for cat in CATEGORIES}
        total = sum(cat_counts.values())
        assert total == n_runs, f"{model}: category sum {total} != {n_runs}"

        recog = sum(1 for rec in records if rec["recognition_at_time"])
        width = sum(1 for rec in records if rec["ambiguous_tstar_last"])

        sbs_hits = sum(
            1 for r in runs if sbs_preds[run_key(r)]["top"] == r["mistake"]
        )
        aao_hits = sum(
            1 for r in runs if aao_preds[run_key(r)]["top"] == r["mistake"]
        )
        assert abs(sbs_hits / n_runs - sbs_eval_top1) < 1e-12
        assert abs(aao_hits / n_runs - aao_eval_top1) < 1e-12

        row = {
            "judge": model,
            "n_runs": n_runs,
            **cat_counts,
            "sum_categories": total,
            "recognition_count": recog,
            "recognition_rate": f"{recog / n_runs:.6f}",
            "ambiguous_tstar_last_width": width,
            "step_by_step_top1_count": sbs_hits,
            "step_by_step_top1_rate": f"{sbs_eval_top1:.6f}",
            "all_at_once_top1_count": aao_hits,
            "all_at_once_top1_rate": f"{aao_eval_top1:.6f}",
        }
        rows.append(row)
        all_examples.append((model, pick_three_examples(records)))

        print(
            f"{model:18s} | {cat_counts['fired_before_tstar']:3d} "
            f"{cat_counts['fired_at_tstar']:3d} {cat_counts['fired_after_tstar']:3d} "
            f"{cat_counts['no_fire']:3d} {cat_counts['ambiguous']:3d} "
            f"| {total:3d} | {recog:5d} {width:5d} "
            f"| {sbs_hits:2d}({sbs_eval_top1:.3f}) | {aao_hits:2d}({aao_eval_top1:.3f})"
        )

    trivial_row, mode_counts = evaluate_trivial_modal_reader(runs)
    rows.append(trivial_row)
    print(
        f"{trivial_row['judge']:18s} | {trivial_row['fired_before_tstar']:3d} "
        f"{trivial_row['fired_at_tstar']:3d} {trivial_row['fired_after_tstar']:3d} "
        f"{trivial_row['no_fire']:3d} {trivial_row['ambiguous']:3d} "
        f"| {trivial_row['sum_categories']:3d} | {trivial_row['recognition_count']:5d} "
        f"{trivial_row['ambiguous_tstar_last_width']:5d} |    N/A |    N/A"
    )
    print(f"Trivial reader LOO modal t* counts across {n_runs} runs: {dict(mode_counts)}")

    csv_path = os.path.join(OUT_DIR, "ca_table.csv")
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    examples_path = os.path.join(OUT_DIR, "ca_examples.md")
    write_examples_md(examples_path, all_examples)
    print(f"Wrote {csv_path} and {examples_path}")


if __name__ == "__main__":
    main()
