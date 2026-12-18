"""Run both example evals against a real model and write a report, a CSV and a figure.

    export ANTHROPIC_API_KEY=...        # or the key for whichever provider you use
    python examples/first_run.py --model anthropic/<model-id> --out first_run

What it does, for each of the two examples (needle, two_hop):
  1. sweeps one compression mode across several keep fractions, plus the
     uncompressed baseline;
  2. writes report.md and report.csv;
  3. draws sweep.png if matplotlib is installed.

Size: each example has 18 samples. With the default four fractions that is
5 runs x 18 samples = 90 model calls per example, 180 in total. Every prompt is
about 40 short lines and the answer is a few tokens. Nothing here calls a model
to compress: the `llm_summary` mode is not used.

Those two examples check your setup. They cannot say anything about the model,
because where the fact sits is the category, so compression decides each cell.
Add --scattered to run a third example where the needed line moves from sample
to sample: another 5 x 18 = 90 calls with the default fractions, and the
"correct when kept" column of its report is a number about the model.
That holds when a quarter or more of the context is kept. At the smallest default
fraction (0.1) only one sample in six still has its line under `head`, and under
`tail` or `ends` some categories lose it in every sample; the report lists those
cells under "Decided by compression". Read "correct when kept" from the rows
where several samples kept the line. Six samples per category leaves few of them;
--scattered-per-category 12 (or up to 60) puts more behind each row at 3 x N
calls per run.

The model name is any Inspect model string (`provider/model-id`). The provider's
Python package must be installed, for example `pip install anthropic`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from inspect_ai import eval as inspect_eval  # noqa: E402

from ctxsqueeze import build_report, build_report_csv, sweep  # noqa: E402
from needle import needle_base  # noqa: E402
from scattered import DEFAULT_PER_CATEGORY, MAX_PER_CATEGORY, scattered_base  # noqa: E402
from two_hop import two_hop_base  # noqa: E402

EXAMPLES = {"needle": needle_base, "two_hop": two_hop_base}
CALLS_PER_EXAMPLE_RUN = 18
DEFAULT_KEEPS = (0.75, 0.5, 0.25, 0.1)


def call_count(keeps, scattered: bool = False, per_category: int = DEFAULT_PER_CATEGORY) -> int:
    """Model calls for one invocation: every example is run once per keep fraction plus once uncompressed."""
    runs = len(set(keeps)) + 1
    samples = CALLS_PER_EXAMPLE_RUN * len(EXAMPLES) + (3 * per_category if scattered else 0)
    return runs * samples


def run(model: str, out: Path, mode: str, keeps: tuple[float, ...], display: str = "full",
        scattered: bool = False, per_category: int = DEFAULT_PER_CATEGORY) -> list[Path]:
    written: list[Path] = []
    examples = dict(EXAMPLES)
    if scattered:
        examples["scattered"] = lambda: scattered_base(per_category=per_category)
    for name, factory in examples.items():
        log_dir = out / name / "logs"
        if log_dir.exists() and any(log_dir.iterdir()):
            raise SystemExit(f"{log_dir} already holds logs. Choose a new --out so two runs are not mixed in one report.")
        logs = inspect_eval(sweep(factory, mode, keeps=keeps), model=model, log_dir=str(log_dir), display=display)
        failed = [log.eval.task for log in logs if log.status != "success"]
        if failed:
            print(f"warning: {name}: these runs did not finish: {', '.join(failed)}", file=sys.stderr)
        report = out / name / "report.md"
        report.write_text(build_report(log_dir, group_by="category"), encoding="utf-8")
        csv_path = out / name / "report.csv"
        csv_path.write_text(build_report_csv(log_dir, group_by="category"), encoding="utf-8")
        written += [report, csv_path]
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("matplotlib is not installed, so no figure was drawn (pip install matplotlib).", file=sys.stderr)
            continue
        from plot_sweep import plot
        written.append(plot(csv_path, out / name / "sweep.png", title=f"{name}: {mode} sweep, {model}"))
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the two ctxsqueeze examples against a real model.")
    ap.add_argument("--model", required=True, help="Inspect model string, e.g. anthropic/<model-id>.")
    ap.add_argument("--out", type=Path, default=Path("first_run"), help="Output folder (default: first_run).")
    ap.add_argument("--mode", default="head", choices=("head", "tail", "middle", "ends"),
                    help="Compression mode for the sweep (default: head).")
    ap.add_argument("--keeps", type=float, nargs="+", default=list(DEFAULT_KEEPS),
                    help="Keep fractions to sweep, each above 0 and at most 1 (default: "
                         + " ".join(str(k) for k in DEFAULT_KEEPS) + "). The baseline runs as well.")
    ap.add_argument("--display", default="full", help="Inspect display mode (full, plain, none).")
    ap.add_argument("--scattered", action="store_true",
                    help=f"Also run the scattered example, the one whose result is about the model: "
                         f"{CALLS_PER_EXAMPLE_RUN} more calls per run (90 more with the default fractions).")
    ap.add_argument("--scattered-per-category", type=int, default=None, metavar="N",
                    help=f"Samples per category in the scattered example (default {DEFAULT_PER_CATEGORY}, "
                         f"at most {MAX_PER_CATEGORY}). Implies --scattered. It has three categories, so each run "
                         f"makes 3 x N calls: 12 gives 180 more calls with the default fractions.")
    args = ap.parse_args()
    scattered = args.scattered or args.scattered_per_category is not None
    per_category = args.scattered_per_category or DEFAULT_PER_CATEGORY
    if not 1 <= per_category <= MAX_PER_CATEGORY:
        ap.error(f"--scattered-per-category must be between 1 and {MAX_PER_CATEGORY}")
    runs = len(set(args.keeps)) + 1
    total = call_count(args.keeps, scattered, per_category)
    if scattered and per_category != DEFAULT_PER_CATEGORY:
        print(f"{runs} runs x ({len(EXAMPLES)} examples x {CALLS_PER_EXAMPLE_RUN} samples + scattered 3 x {per_category} samples) "
              f"= {total} model calls to {args.model}")
    else:
        n_examples = len(EXAMPLES) + (1 if scattered else 0)
        print(f"{n_examples} examples x {runs} runs x {CALLS_PER_EXAMPLE_RUN} samples = {total} model calls to {args.model}")
    for path in run(args.model, args.out, args.mode, tuple(args.keeps), args.display, scattered=scattered,
                    per_category=per_category):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
