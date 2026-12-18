"""Draw a degradation curve from a ctxsqueeze CSV report.

    ctxsqueeze report logs/sweep --group-by category --format csv -o sweep.csv
    python examples/plot_sweep.py sweep.csv -o sweep.png

One line per group: the share of context kept on the x axis, the pass rate on
the y axis, and a band for the 95% Wilson interval. The baseline (nothing
compressed) is the point at keep = 1. Points from cells flagged as a small
sample are drawn hollow, so a curve built on six samples does not look as
solid as one built on sixty.

Needs matplotlib (pip install matplotlib). The CSV reading has no dependencies.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_curves(csv_path: str | Path, mode: str | None = None) -> tuple[str, dict[str, list[dict]]]:
    """Read a report CSV into {group: [points sorted from most kept to least]}.

    Returns (mode, curves). If the CSV holds several compressing modes, pass
    `mode` to choose one. Baseline rows (mode `none`) join every curve at keep 1.
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    modes = sorted({r["mode"] for r in rows if r["mode"] != "none"})
    if not modes:
        raise ValueError("the CSV has only baseline rows; run a sweep first")
    if mode is None:
        if len(modes) > 1:
            raise ValueError(f"the CSV holds several modes ({', '.join(modes)}); choose one with --mode")
        mode = modes[0]
    elif mode not in modes:
        raise ValueError(f"mode {mode!r} is not in the CSV; found {', '.join(modes)}")
    curves: dict[str, list[dict]] = {}
    for r in rows:
        if r["mode"] not in (mode, "none"):
            continue
        curves.setdefault(r["group"], []).append({
            "keep": float(r["keep"]),
            "rate": float(r["rate"]),
            "ci_low": float(r["ci_low"]),
            "ci_high": float(r["ci_high"]),
            "k": int(r["k"]),
            "n": int(r["n"]),
            "small_sample": r["small_sample"] == "True",
        })
    for points in curves.values():
        points.sort(key=lambda p: -p["keep"])
    return mode, curves


def plot(csv_path: str | Path, out: str | Path, mode: str | None = None, title: str | None = None) -> Path:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit("plot_sweep.py needs matplotlib. Install it with: pip install matplotlib") from e

    mode, curves = load_curves(csv_path, mode)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for group, points in sorted(curves.items()):
        xs = [p["keep"] for p in points]
        (line,) = ax.plot(xs, [p["rate"] for p in points], label=group, linewidth=1.8)
        ax.fill_between(xs, [p["ci_low"] for p in points], [p["ci_high"] for p in points],
                        color=line.get_color(), alpha=0.12, linewidth=0)
        for p in points:
            ax.plot(p["keep"], p["rate"], marker="o", markersize=6, color=line.get_color(),
                    markerfacecolor="white" if p["small_sample"] else line.get_color())
    ax.set_xlim(1.03, 0)  # most context on the left, least on the right
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("share of context kept")
    ax.set_ylabel("pass rate (95% Wilson interval)")
    ax.set_title(title or f"Compression mode: {mode}")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
    if any(p["small_sample"] for points in curves.values() for p in points):
        fig.text(0.01, 0.01, "Hollow points: small sample.", fontsize=8, color="0.35")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", type=Path, help="CSV from: ctxsqueeze report DIR --format csv")
    ap.add_argument("-o", "--out", type=Path, default=Path("sweep.png"), help="Image file to write (default: sweep.png).")
    ap.add_argument("--mode", help="Compression mode to plot, when the CSV holds several.")
    ap.add_argument("--title", help="Heading for the figure.")
    args = ap.parse_args()
    try:
        print(f"Wrote {plot(args.csv, args.out, args.mode, args.title)}")
    except ValueError as e:
        ap.exit(2, f"plot_sweep.py: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
