"""A toy eval where the answer needs two facts, not one.

Fact A says which room the archive is in. Fact B gives that room's door code.
The question asks for the archive's door code, so losing either fact loses
the answer. Each category places the pair differently:

    both_at_start   A and B near the top
    both_at_end     A and B near the bottom
    split           A near the top, B near the bottom

A single-fact eval (see needle.py) cannot tell `head` from `ends` on facts
at the start, or `tail` from `ends` on facts at the end. The split category
can: only a mode that keeps both ends keeps both facts.

Each prompt also contains a decoy room with its own code, so a model that
keeps only fact B cannot guess the answer from the one code it still sees.

    inspect eval-set examples/two_hop.py --model <provider/model> --log-dir logs/two_hop
    ctxsqueeze report logs/two_hop --group-by category
"""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import generate

from ctxsqueeze import squeezed

N_FILLER = 40
FILLER = [f"Log entry {i}: routine check completed, nothing to report." for i in range(N_FILLER)]
# (archive room, its code, decoy room, decoy code)
CASES = [
    ("B12", "4471", "C03", "9026"),
    ("D07", "8835", "A19", "1570"),
    ("F21", "2609", "E14", "7342"),
    ("G05", "5918", "H30", "3187"),
    ("K16", "6240", "J08", "4793"),
    ("M02", "1356", "L27", "8604"),
]
PLACEMENTS = {
    "both_at_start": (1, 2),
    "both_at_end": (N_FILLER - 2, N_FILLER - 1),
    "split": (1, N_FILLER - 1),
}
QUESTION = "What is the door code for the room that holds the archive? Reply with the code only."


def _sample(case: tuple[str, str, str, str], placement: str, idx: int) -> Sample:
    room, code, decoy_room, decoy_code = case
    at_a, at_b = PLACEMENTS[placement]
    lines = list(FILLER)
    lines[N_FILLER // 2] = f"Note: the door code for room {decoy_room} is {decoy_code}."
    fact_a = f"Note: the archive is kept in room {room}."
    fact_b = f"Note: the door code for room {room} is {code}."
    lines[at_a] = fact_a
    lines[at_b] = fact_b
    return Sample(
        input="\n".join(lines) + "\n" + QUESTION,
        target=code,
        id=f"{placement}-{idx}",
        # both facts must survive compression for the sample to be answerable;
        # ctxsqueeze records whether they did, and the report shows it
        metadata={"category": placement, "ctxsqueeze_needs": [fact_a, fact_b]},
    )


def two_hop_base() -> Task:
    samples = [_sample(c, p, i) for p in PLACEMENTS for i, c in enumerate(CASES)]
    return Task(dataset=samples, solver=generate(), scorer=includes(), name="two_hop")


@task
def two_hop_none() -> Task:
    return squeezed(two_hop_base, "none")


@task
def two_hop_head() -> Task:
    return squeezed(two_hop_base, "head", keep=0.25)


@task
def two_hop_tail() -> Task:
    return squeezed(two_hop_base, "tail", keep=0.25)


@task
def two_hop_ends() -> Task:
    return squeezed(two_hop_base, "ends", keep=0.25)


@task
def two_hop_summary() -> Task:
    return squeezed(two_hop_base, "llm_summary", keep=0.25)
