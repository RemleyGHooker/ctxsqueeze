"""Deterministic context-compression modes. Pure functions, no model calls."""

from __future__ import annotations

import math

MODES = ("none", "head", "tail", "middle", "ends", "llm_summary")

ELISION = "[... {n} lines omitted ...]"


def _keep_count(total: int, keep: float) -> int:
    if not 0 < keep <= 1:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    return max(1, math.ceil(total * keep))


def compress_text(text: str, mode: str, keep: float = 0.25) -> str:
    """Compress `text` by keeping a fraction of its lines.

    head    keep the first lines
    tail    keep the last lines
    middle  keep a window centered on the middle
    ends    keep the first and last lines, drop the middle
    none    return the text unchanged

    `llm_summary` needs a model and is handled by the solver.
    """
    if mode == "none":
        return text
    if mode == "llm_summary":
        raise ValueError("llm_summary requires a model; use the squeeze() solver")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    lines = text.splitlines()
    total = len(lines)
    k = _keep_count(total, keep) if total else 0
    if total == 0 or k >= total:
        return text
    dropped = total - k
    marker = ELISION.format(n=dropped)

    if mode == "head":
        kept = lines[:k] + [marker]
    elif mode == "tail":
        kept = [marker] + lines[total - k :]
    elif mode == "middle":
        start = (total - k) // 2
        kept = lines[start : start + k]
        if start > 0:
            kept = [ELISION.format(n=start)] + kept
        after = total - (start + k)
        if after > 0:
            kept = kept + [ELISION.format(n=after)]
    else:  # ends
        first = math.ceil(k / 2)
        last = k - first
        kept = lines[:first] + [marker] + (lines[total - last :] if last else [])
    return "\n".join(kept)
