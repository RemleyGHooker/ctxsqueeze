"""A toy eval that shows the effect: the fact needed to answer sits at a
different position in the context for each category.

Run every condition against a real model:

    inspect eval-set examples/needle.py --model <provider/model> --log-dir logs/needle
    ctxsqueeze report logs/needle --group-by category
"""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import generate

from ctxsqueeze import squeezed

FILLER = [f"Log entry {i}: routine check completed, nothing to report." for i in range(40)]
CODES = ["amber-41", "cobalt-17", "juniper-88", "saffron-23", "indigo-56", "walnut-72"]


def _sample(code: str, position: str, idx: int) -> Sample:
    lines = list(FILLER)
    where = {"start": 1, "middle": len(lines) // 2, "end": len(lines) - 1}[position]
    lines.insert(where, f"Note: the access code is {code}.")
    prompt = "\n".join(lines) + "\nWhat is the access code? Reply with the code only."
    return Sample(input=prompt, target=code, id=f"{position}-{idx}", metadata={"category": f"fact_at_{position}"})


def needle_base() -> Task:
    samples = [_sample(c, pos, i) for pos in ("start", "middle", "end") for i, c in enumerate(CODES)]
    return Task(dataset=samples, solver=generate(), scorer=includes(), name="needle")


@task
def needle_none() -> Task:
    return squeezed(needle_base, "none")


@task
def needle_head() -> Task:
    return squeezed(needle_base, "head", keep=0.25)


@task
def needle_tail() -> Task:
    return squeezed(needle_base, "tail", keep=0.25)


@task
def needle_summary() -> Task:
    return squeezed(needle_base, "llm_summary", keep=0.25)
