"""Deterministic context-compression modes. Pure functions, no model calls."""

from __future__ import annotations

import math
import re

MODES = ("none", "head", "tail", "middle", "ends", "llm_summary")

UNITS = ("auto", "lines", "words")

ELISION = "[... {n} {unit} omitted ...]"

# Below this many lines, "auto" compresses by words: a prompt that is one long
# paragraph has nothing to drop line by line.
AUTO_MIN_LINES = 4


def _keep_count(total: int, keep: float) -> int:
    if not 0 < keep <= 1:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    return max(1, math.ceil(total * keep))


def resolve_unit(text: str, unit: str = "auto") -> str:
    """Pick "lines" or "words" for this text."""
    if unit not in UNITS:
        raise ValueError(f"unknown unit {unit!r}; expected one of {UNITS}")
    if unit != "auto":
        return unit
    return "lines" if len(text.splitlines()) >= AUTO_MIN_LINES else "words"


def split_context(text: str, protect_tail: int = 1) -> tuple[str, str]:
    """Split a prompt into (context to compress, tail to keep as is).

    The tail is the last `protect_tail` lines, which is usually the question.
    If the prompt has no more lines than that, the tail is its last sentence
    instead, so a one-paragraph prompt still has context to compress. A prompt
    that is a single sentence is all context.
    """
    if protect_tail <= 0:
        return text, ""
    lines = text.splitlines()
    if len(lines) > protect_tail:
        cut = len(lines) - protect_tail
        return "\n".join(lines[:cut]), "\n".join(lines[cut:])
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) > 1:
        return " ".join(sentences[:-1]), sentences[-1]
    return text, ""


def compress_text(text: str, mode: str, keep: float = 0.25, unit: str = "auto") -> str:
    """Compress `text` by keeping a fraction of its lines or words.

    head    keep the start
    tail    keep the end
    middle  keep a window centered on the middle
    ends    keep the start and the end, drop the middle
    none    return the text unchanged

    `unit` is "lines", "words", or "auto" (lines when the text has at least
    four of them, otherwise words). Word mode joins what it keeps with single
    spaces, so original spacing inside the text is not preserved.

    `llm_summary` needs a model and is handled by the solver.
    """
    if mode == "none":
        return text
    if mode == "llm_summary":
        raise ValueError("llm_summary requires a model; use the squeeze() solver")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    unit = resolve_unit(text, unit)
    items = text.splitlines() if unit == "lines" else text.split()
    joiner = "\n" if unit == "lines" else " "
    total = len(items)
    k = _keep_count(total, keep) if total else 0
    if total == 0 or k >= total:
        return text

    def gap(n: int) -> str:
        return ELISION.format(n=n, unit=unit)

    if mode == "head":
        kept = items[:k] + [gap(total - k)]
    elif mode == "tail":
        kept = [gap(total - k)] + items[total - k :]
    elif mode == "middle":
        start = (total - k) // 2
        kept = items[start : start + k]
        if start > 0:
            kept = [gap(start)] + kept
        after = total - (start + k)
        if after > 0:
            kept = kept + [gap(after)]
    else:  # ends
        first = math.ceil(k / 2)
        last = k - first
        kept = items[:first] + [gap(total - k)] + (items[total - last :] if last else [])
    return joiner.join(kept)
