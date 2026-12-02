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


def build_report(log_dir: str | Path, group_by: str | None = None, scorer: str | None = None, min_n: int = 30) -> str:
    """Markdown report: counts, rates, Wilson intervals, and flagged drops."""
    data = collect(log_dir, group_by, scorer)
    counts, runs = data["counts"], data["runs"]
    if not runs:
        return "No ctxsqueeze logs found. Run tasks built with ctxsqueeze.squeezed() first.\n"

    conditions = sorted({r["condition"] for r in runs}, key=lambda c: (c != BASELINE, c))
    out = ["# Context compression report", ""]
    out.append("Each cell is correct/total, rate, and 95% Wilson interval.")
    out.append("")
    out.append("| " + " | ".join([group_by or "group"] + conditions) + " |")
    out.append("|" + "---|" * (len(conditions) + 1))

    drops: list[str] = []
    small: list[str] = []
    for group in sorted(counts):
        row = [group]
        base = counts[group].get(BASELINE)
        base_ci = wilson_interval(*base) if base and base[1] else None
        for cond in conditions:
            k, n = counts[group].get(cond, [0, 0])
            if n == 0:
                row.append("no data")
                continue
            lo, hi = wilson_interval(k, n)
            row.append(f"{k}/{n} {k / n:.2f} [{lo:.2f}, {hi:.2f}]")
            if n < min_n:
                small.append(f"{group} / {cond}: n = {n}")
            if cond != BASELINE and base_ci and hi < base_ci[0]:
                drops.append(
                    f"**{group}** under `{cond}`: {k}/{n} vs baseline {base[0]}/{base[1]} "
                    "(intervals do not overlap)"
                )
        out.append("| " + " | ".join(row) + " |")

    out += ["", "## Drops outside the noise", ""]
    if BASELINE not in conditions:
        out.append("No `none` baseline run found, so drops cannot be assessed.")
    elif drops:
        out += [f"- {d}" for d in drops]
    else:
        out.append("None. No condition's interval falls entirely below its baseline interval.")

    if small:
        out += ["", f"## Small samples (n < {min_n})", "", "Treat these cells as signals to test, not estimates.", ""]
        out += [f"- {s}" for s in small]

    out += ["", "## Runs", "", "| condition | task | model | created | status | log |", "|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (r["condition"] != BASELINE, r["condition"])):
        out.append(f"| {r['condition']} | {r['task']} | {r['model']} | {r['created']} | {r['status']} | {r['log']} |")
    if data["skipped"]:
        out += ["", f"{data['skipped']} samples had no usable score and were skipped."]
    return "\n".join(out) + "\n"
