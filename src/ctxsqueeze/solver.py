"""Inspect solver that compresses the user prompt before the task's own solver runs."""

from __future__ import annotations

from typing import Callable

from inspect_ai import Task, task_with
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model
from inspect_ai.solver import Generate, Solver, TaskState, chain, solver

from .compress import MODES, compress_text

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
        summary_instruction: system prompt for llm_summary. `{budget}` is
            replaced with the word budget.

    For llm_summary the summarizer is the model bound to the "compressor"
    role (`--model-role compressor=...`), or the task model if none is bound.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        original = state.user_prompt.text
        lines = original.splitlines()
        cut = max(0, len(lines) - protect_tail) if protect_tail > 0 else len(lines)
        context, tail = "\n".join(lines[:cut]), "\n".join(lines[cut:])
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
            compressed = compress_text(context, mode, keep)
        if tail and mode != "none":
            compressed = f"{compressed}\n{tail}" if compressed else tail
        elif mode == "none":
            compressed = original
        state.user_prompt.text = compressed
        state.metadata[METADATA_KEY] = {
            "mode": mode,
            "keep": keep,
            "protect_tail": protect_tail,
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
