"""Draws the picture used in README.md. Needs matplotlib and ctxsqueeze itself:

    pip install -e .            # or: PYTHONPATH=src
    python3 docs/img/make_figures.py

A schematic of what each compression mode keeps from a 20-line context at keep=0.5.
It imports ctxsqueeze's own split_context() and compress_text(), so the picture cannot
drift from the code; without the package installed it stops with an ImportError. It shows
no model and no result. Rerun on Dec 21 from main, it wrote a byte-identical modes.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ctxsqueeze.compress import compress_text, split_context

OUT = Path(__file__).parent
INK, MUTED, RULE, PAPER, KEPT, CUT = "#0F1B33", "#5B6781", "#D9DFEA", "#FFFFFF", "#2F6FB3", "#EEF1F6"
N = 20
lines = [f"line {i:02d}" for i in range(N)]
question = "QUESTION"
text = "\n".join(lines + [question])
rows = [("none", "everything (the baseline)"), ("head", "the start"), ("tail", "the end"),
        ("middle", "a window in the middle"), ("ends", "the start and the end")]

fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
fig.patch.set_facecolor(PAPER)
for r, (mode, what) in enumerate(rows):
    body, tail = split_context(text, protect_tail=1)  # the last line is set aside, as squeezed() does by default
    out = body if mode == "none" else compress_text(body, mode, keep=0.5)
    kept = set(out.splitlines()) | set(tail.splitlines())
    y = -r
    for i, ln in enumerate(lines):
        ax.add_patch(Rectangle((i, y - 0.32), 0.9, 0.64, fc=KEPT if ln in kept else CUT, ec="none"))
    ax.add_patch(Rectangle((N + 0.4, y - 0.32), 2.2, 0.64, fc=INK if question in kept else CUT, ec="none"))
    ax.text(-0.5, y, mode, ha="right", va="center", fontsize=10.5, color=INK, family="monospace")
    ax.text(N + 3.0, y, what, ha="left", va="center", fontsize=9, color=MUTED)
ax.text(0, 0.75, "context, first line to last", fontsize=8.5, color=MUTED)
ax.text(N + 0.4, 0.75, "last line", fontsize=8.5, color=MUTED)
ax.set_xlim(-3.5, N + 12)
ax.set_ylim(-len(rows) - 0.1, 1.3)
ax.axis("off")
ax.set_title("What each mode keeps of a 20-line context at keep = 0.5 (blue = kept)", loc="left", fontsize=12, color=INK)
ax.text(-3.4, -len(rows) + 0.15, "The last line, usually the question, is never cut by default. The sixth mode, llm_summary, replaces the context with a model-written summary.",
        fontsize=8.5, color=MUTED)
fig.tight_layout()
fig.savefig(OUT / "modes.png", facecolor=PAPER)
print("wrote", OUT / "modes.png")
