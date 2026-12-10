"""A lookup eval where position and category are not the same thing.

In `needle.py` and `two_hop.py` the needed fact sits at a fixed place, and that
place is the category, so `head`, `tail` and `ends` decide every cell before the
model is asked anything. Here the needed line lands somewhere different in every
sample, and the category is how many look-alike lines sit in the context with it
(none, one or three). When a quarter to three quarters of the context is kept,
some samples in every category keep the needed line and some lose it, so the
report's "correct when kept" column is a number about the model: how often it
picks the right line when the line is there. Keep much less than a quarter and a
whole category can lose its line; the report says so when that happens.

Positions come from a seeded generator. The seed is a task parameter, it is used,
and it is recorded in every sample's metadata with the position it produced. One
seed always gives the same dataset; a different seed gives a different one.

    inspect eval-set examples/scattered.py --model <provider/model> --log-dir logs/scattered
    ctxsqueeze report logs/scattered --group-by category
"""

import random

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import generate

from ctxsqueeze import squeezed

FILLER = [f"Log entry {i}: routine check completed, nothing to report." for i in range(40)]
PLACES = ["east vault", "north gate", "records room", "boiler room", "loading dock", "server cage"]
CODES = ["amber-41", "cobalt-17", "juniper-88", "saffron-23", "indigo-56", "walnut-72"]
OTHER_PLACES = ["west annex", "roof hatch", "mail room"]
OTHER_CODES = ["garnet-09", "pewter-64", "sorrel-35"]
DISTRACTORS = (0, 1, 3)
DEFAULT_SEED = 7


def _note(place: str, code: str) -> str:
    return f"Note: the access code for the {place} is {code}."


def build_samples(seed: int = DEFAULT_SEED) -> list[Sample]:
    """18 samples: 6 per category. Within a category the needed line falls once in
    each sixth of the context, in a seeded random order and at a seeded random
    offset, so no compression mode keeps or cuts a whole category."""
    samples = []
    n = len(FILLER)
    for n_distractors in DISTRACTORS:
        rng = random.Random(f"{seed}:{n_distractors}")
        strata = list(range(len(PLACES)))
        rng.shuffle(strata)
        for idx, (place, code) in enumerate(zip(PLACES, CODES)):
            width = n / len(PLACES)
            at = int(strata[idx] * width + rng.random() * width)
            needed = _note(place, code)
            lines = list(FILLER)
            lines.insert(at, needed)
            for k in range(n_distractors):
                lines.insert(rng.randrange(len(lines) + 1), _note(OTHER_PLACES[k], OTHER_CODES[k]))
            position = lines.index(needed) / (len(lines) - 1)
            prompt = "\n".join(lines) + f"\nWhat is the access code for the {place}? Reply with the code only."
            samples.append(Sample(
                input=prompt, target=code, id=f"d{n_distractors}-{idx}",
                metadata={"category": f"distractors_{n_distractors}", "seed": seed,
                          "needed_position": round(position, 3), "ctxsqueeze_needs": [needed]},
            ))
    return samples


def scattered_base(seed: int = DEFAULT_SEED) -> Task:
    return Task(dataset=build_samples(seed), solver=generate(), scorer=includes(), name="scattered")


@task
def scattered_none(seed: int = DEFAULT_SEED) -> Task:
    return squeezed(lambda: scattered_base(seed), "none")


@task
def scattered_head(seed: int = DEFAULT_SEED) -> Task:
    return squeezed(lambda: scattered_base(seed), "head", keep=0.5)


@task
def scattered_tail(seed: int = DEFAULT_SEED) -> Task:
    return squeezed(lambda: scattered_base(seed), "tail", keep=0.5)


@task
def scattered_ends(seed: int = DEFAULT_SEED) -> Task:
    return squeezed(lambda: scattered_base(seed), "ends", keep=0.5)
