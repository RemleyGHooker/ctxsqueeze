"""Aggregate Inspect logs from several compression conditions into one table."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from inspect_ai.log import list_eval_logs, read_eval_log
from inspect_ai.scorer import value_to_float

from .solver import METADATA_KEY

BASELINE = "none"


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _is_correct(score_value: Any, to_float) -> bool | None:
    try:
        return to_float(score_value) >= 1.0
    except Exception:
        return None


def collect(log_dir: str | Path, group_by: str | None = None, scorer: str | None = None) -> dict[str, Any]:
    """Read every log in `log_dir` and count correct/total per (group, condition)."""
    to_float = value_to_float()
    counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    runs: list[dict[str, Any]] = []
    skipped = 0
    for info in list_eval_logs(str(log_dir)):
        log = read_eval_log(info)
        meta = (log.eval.metadata or {}).get(METADATA_KEY)
        if not meta:
            continue
        condition = meta["condition"]
        runs.append(
            {
                "condition": condition,
                "task": log.eval.task,
                "model": log.eval.model,
                "created": log.eval.created,
                "status": log.status,
                "log": Path(str(info.name)).name,
            }
        )
        for sample in log.samples or []:
            if not sample.scores:
                skipped += 1
                continue
            name = scorer or next(iter(sample.scores))
            if name not in sample.scores:
                skipped += 1
                continue
            ok = _is_correct(sample.scores[name].value, to_float)
            if ok is None:
                skipped += 1
                continue
            group = str((sample.metadata or {}).get(group_by, "unlabeled")) if group_by else "all"
            cell = counts[group][condition]
            cell[0] += int(ok)
            cell[1] += 1
    return {"counts": counts, "runs": runs, "skipped": skipped}


def _condition_order(condition: str) -> tuple:
    """Baseline first, then by mode, then from most kept to least."""
    mode, _, keep = condition.partition("@")
    try:
        return (condition != BASELINE, mode, -float(keep))
    except ValueError:
        return (condition != BASELINE, mode, 0.0)


def build_report_data(
    log_dir: str | Path, group_by: str | None = None, scorer: str | None = None, min_n: int = 30
) -> dict[str, Any]:
    """The report as plain data, ready for json.dumps or a plotting script.

    Keys: group_by, min_n, baseline, has_baseline, conditions, cells, drops,
    runs, skipped. Each cell is one (group, condition) pair with k, n, rate,
    ci_low, ci_high, small_sample and drop (True when the cell's interval lies
    entirely below the baseline interval for that group).
    """
    data = collect(log_dir, group_by, scorer)
    counts, runs = data["counts"], data["runs"]
    conditions = sorted({r["condition"] for r in runs}, key=_condition_order)
    cells: list[dict[str, Any]] = []
    for group in sorted(counts):
        base = counts[group].get(BASELINE)
        base_ci = wilson_interval(*base) if base and base[1] else None
        for cond in conditions:
            k, n = counts[group].get(cond, [0, 0])
            if n == 0:
                continue
            lo, hi = wilson_interval(k, n)
            cells.append(
                {
                    "group": group,
                    "condition": cond,
                    "k": k,
                    "n": n,
                    "rate": k / n,
                    "ci_low": lo,
                    "ci_high": hi,
                    "small_sample": n < min_n,
                    "drop": bool(cond != BASELINE and base_ci and hi < base_ci[0]),
                    "baseline_k": base[0] if base_ci else None,
                    "baseline_n": base[1] if base_ci else None,
                }
            )
    return {
        "group_by": group_by,
        "min_n": min_n,
        "baseline": BASELINE,
        "has_baseline": BASELINE in conditions,
        "conditions": conditions,
        "cells": cells,
        "drops": [c for c in cells if c["drop"]],
        "runs": sorted(
            ({**r, "created": str(r["created"])} for r in runs),
            key=lambda r: (r["condition"] != BASELINE, r["condition"]),
        ),
        "skipped": data["skipped"],
    }


CSV_COLUMNS = ("group", "condition", "mode", "keep", "k", "n", "rate", "ci_low", "ci_high",
               "small_sample", "drop", "baseline_k", "baseline_n")


def build_report_csv(log_dir: str | Path, group_by: str | None = None, scorer: str | None = None, min_n: int = 30) -> str:
    """The report cells as CSV, one row per (group, condition).

    `condition` is split into `mode` and `keep` so a sweep plots directly:
    keep on the x axis, rate on the y axis, one line per group. The baseline
    row has mode `none` and keep 1.
    """
    import csv
    import io

    data = build_report_data(log_dir, group_by, scorer, min_n)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for cell in data["cells"]:
        mode, _, keep = cell["condition"].partition("@")
        row = {**cell, "mode": mode, "keep": keep if keep else "1"}
        for key in ("rate", "ci_low", "ci_high"):
            row[key] = f"{cell[key]:.4f}"
        for key in ("baseline_k", "baseline_n"):
            row[key] = "" if cell[key] is None else cell[key]
        writer.writerow(row)
    return buf.getvalue()


def build_report(log_dir: str | Path, group_by: str | None = None, scorer: str | None = None, min_n: int = 30) -> str:
    """Markdown report: counts, rates, Wilson intervals, and flagged drops."""
    data = build_report_data(log_dir, group_by, scorer, min_n)
    if not data["runs"]:
        return "No ctxsqueeze logs found. Run tasks built with ctxsqueeze.squeezed() first.\n"

    conditions = data["conditions"]
    by_cell = {(c["group"], c["condition"]): c for c in data["cells"]}
    out = ["# Context compression report", ""]
    out.append("Each cell is correct/total, rate, and 95% Wilson interval.")
    out.append("")
    out.append("| " + " | ".join([group_by or "group"] + conditions) + " |")
    out.append("|" + "---|" * (len(conditions) + 1))
    for group in sorted({c["group"] for c in data["cells"]}):
        row = [group]
        for cond in conditions:
            c = by_cell.get((group, cond))
            row.append(f"{c['k']}/{c['n']} {c['rate']:.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}]" if c else "no data")
        out.append("| " + " | ".join(row) + " |")

    out += ["", "## Drops outside the noise", ""]
    if not data["has_baseline"]:
        out.append("No `none` baseline run found, so drops cannot be assessed.")
    elif data["drops"]:
        out += [
            f"- **{c['group']}** under `{c['condition']}`: {c['k']}/{c['n']} vs baseline "
            f"{c['baseline_k']}/{c['baseline_n']} (intervals do not overlap)"
            for c in data["drops"]
        ]
    else:
        out.append("None. No condition's interval falls entirely below its baseline interval.")

    small = [c for c in data["cells"] if c["small_sample"]]
    if small:
        out += ["", f"## Small samples (n < {min_n})", "", "Treat these cells as signals to test, not estimates.", ""]
        out += [f"- {c['group']} / {c['condition']}: n = {c['n']}" for c in small]

    out += ["", "## Runs", "", "| condition | task | model | created | status | log |", "|---|---|---|---|---|---|"]
    for r in data["runs"]:
        out.append(f"| {r['condition']} | {r['task']} | {r['model']} | {r['created']} | {r['status']} | {r['log']} |")
    if data["skipped"]:
        out += ["", f"{data['skipped']} samples had no usable score and were skipped."]
    return "\n".join(out) + "\n"
