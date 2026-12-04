"""Inspect solver that compresses the user prompt before the task's own solver runs."""

from __future__ import annotations

from typing import Callable, Sequence

from inspect_ai import Task, task_with
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model
from inspect_ai.solver import Generate, Solver, TaskState, chain, solver

from .compress import MODES, UNITS, compress_text, resolve_unit, split_context

DEFAULT_SUMMARY_INSTRUCTION = (
    "Summarize the following material so that someone could still complete a task "
    "that depends on it. Keep concrete facts, names, numbers, and relationships. "
    "Use at most {budget} words. Output only the summary."
)

METADATA_KEY = "ctxsqueeze"


@solver
def squeeze(
    mode: str = "head",
    keep: float = 0.25,
    protect_tail: int = 1,
    unit: str = "auto",
    summary_instruction: str = DEFAULT_SUMMARY_INSTRUCTION,
) -> Solver:
    """Compress the sample's user prompt in place.

    Args:
        mode: one of ctxsqueeze.MODES.
        keep: fraction of the original to keep (lines for the deterministic
            modes, words for llm_summary).
        protect_tail: number of trailing lines that are never compressed. Most
            prompts end with the actual question or instruction; the default of 1
            keeps it, so you measure lost context and not a lost question. Set 0
            to compress everything.
        unit: "lines", "words", or "auto" for the deterministic modes. Auto
            uses lines when the context has at least four, otherwise words, so a
            one-paragraph prompt still compresses.
        summary_instruction: system prompt for llm_summary. `{budget}` is
            replaced with the word budget.

    For llm_summary the summarizer is the model bound to the "compressor"
    role (`--model-role compressor=...`), or the task model if none is bound.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if unit not in UNITS:
        raise ValueError(f"unknown unit {unit!r}; expected one of {UNITS}")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        original = state.user_prompt.text
        context, tail = split_context(original, protect_tail)
        used_unit = None
        if mode == "llm_summary":
            budget = max(1, int(len(context.split()) * keep))
            model = get_model(role="compressor", default=str(state.model))
            out = await model.generate(
                [
                    ChatMessageSystem(content=summary_instruction.format(budget=budget)),
                    ChatMessageUser(content=context),
                ]
            )
            compressed = out.completion
        else:
            if mode != "none":
                used_unit = resolve_unit(context, unit)
            compressed = compress_text(context, mode, keep, unit)
        if tail and mode != "none":
            compressed = f"{compressed}\n{tail}" if compressed else tail
        elif mode == "none":
            compressed = original
        state.user_prompt.text = compressed
        state.metadata[METADATA_KEY] = {
            "mode": mode,
            "keep": keep,
            "protect_tail": protect_tail,
            "unit": used_unit,
            "original_chars": len(original),
            "compressed_chars": len(compressed),
        }
        return state

    return solve


def squeezed(
    task_factory: Callable[[], Task],
    mode: str,
    keep: float = 0.25,
    **squeeze_args,
) -> Task:
    """Return a fresh copy of a task with compression applied before its solver.

    `task_factory` must build a new Task on each call (pass the @task function
    itself, not an instance), because Inspect's task_with edits in place.
    """
    task = task_factory()
    condition = "none" if mode == "none" else f"{mode}@{keep:g}"
    return task_with(
        task,
        solver=chain(squeeze(mode=mode, keep=keep, **squeeze_args), task.solver),
        name=f"{task.name}__{condition}",
        metadata={**(task.metadata or {}), METADATA_KEY: {"condition": condition, "mode": mode, "keep": keep}},
    )


def sweep(
    task_factory: Callable[[], Task],
    mode: str = "head",
    keeps: Sequence[float] = (0.75, 0.5, 0.25, 0.1),
    baseline: bool = True,
    **squeeze_args,
) -> list[Task]:
    """One task per keep fraction, for a degradation curve from a single call.

    Returns the uncompressed baseline first (unless `baseline=False`), then one
    task per fraction from most kept to least. Pass the list to
    `inspect_ai.eval` or `eval_set`, or return each from a @task function.
    """
    if mode == "none":
        raise ValueError("sweep needs a compressing mode; the baseline is added for you")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    fractions = sorted(set(keeps), reverse=True)
    if not fractions:
        raise ValueError("keeps is empty")
    for k in fractions:
        if not 0 < k <= 1:
            raise ValueError(f"keep must be in (0, 1]; got {k}")
    tasks = [squeezed(task_factory, "none")] if baseline else []
    return tasks + [squeezed(task_factory, mode, keep=k, **squeeze_args) for k in fractions]
