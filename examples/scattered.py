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
DEFAULT_PER_CATEGORY = 6

# More places and codes, for runs with more than six samples per category. The first
# six of each list are the originals, so the default dataset is unchanged.
_WINGS = ["north", "south", "east", "west", "upper", "lower"]
_ROOMS = ["archive", "workshop", "stairwell", "pump room", "cold store", "print shop", "switch room", "tool crib", "plant room"]
_WORDS = ["basalt", "cedar", "dahlia", "ember", "fennel", "garnet", "heron", "ivory", "jasper", "kestrel",
          "linden", "marrow", "nickel", "ochre", "poplar", "quartz", "russet", "sable", "thistle", "umber",
          "violet", "willow", "yarrow", "zircon"]
ALL_PLACES = PLACES + [f"{w} {r}" for r in _ROOMS for w in _WINGS]
ALL_CODES = CODES + [f"{w}-{10 + (i * 37) % 90}" for i, w in enumerate(_WORDS * 3)][: len(ALL_PLACES) - len(CODES)]
MAX_PER_CATEGORY = len(ALL_PLACES)


def _note(place: str, code: str) -> str:
    return f"Note: the access code for the {place} is {code}."


def build_samples(seed: int = DEFAULT_SEED, per_category: int = DEFAULT_PER_CATEGORY) -> list[Sample]:
    """`per_category` samples in each of three categories (6 by default, so 18).
    Within a category the context is cut into `per_category` equal slices and the
    needed line falls once in each, in a seeded random order and at a seeded random
    offset, so its positions are spread over the whole context."""
    if not 1 <= per_category <= MAX_PER_CATEGORY:
        raise ValueError(f"per_category must be between 1 and {MAX_PER_CATEGORY}")
    samples = []
    n = len(FILLER)
    places, codes = ALL_PLACES[:per_category], ALL_CODES[:per_category]
    for n_distractors in DISTRACTORS:
        rng = random.Random(f"{seed}:{n_distractors}")
        strata = list(range(per_category))
        rng.shuffle(strata)
        for idx, (place, code) in enumerate(zip(places, codes)):
            width = n / per_category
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


def scattered_base(seed: int = DEFAULT_SEED, per_category: int = DEFAULT_PER_CATEGORY) -> Task:
    return Task(dataset=build_samples(seed, per_category), solver=generate(), scorer=includes(), name="scattered")


@task
def scattered_none(seed: int = DEFAULT_SEED, per_category: int = DEFAULT_PER_CATEGORY) -> Task:
    return squeezed(lambda: scattered_base(seed, per_category), "none")


@task
def scattered_head(seed: int = DEFAULT_SEED, per_category: int = DEFAULT_PER_CATEGORY) -> Task:
    return squeezed(lambda: scattered_base(seed, per_category), "head", keep=0.5)


@task
def scattered_tail(seed: int = DEFAULT_SEED, per_category: int = DEFAULT_PER_CATEGORY) -> Task:
    return squeezed(lambda: scattered_base(seed, per_category), "tail", keep=0.5)


@task
def scattered_ends(seed: int = DEFAULT_SEED, per_category: int = DEFAULT_PER_CATEGORY) -> Task:
    return squeezed(lambda: scattered_base(seed, per_category), "ends", keep=0.5)
