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
from two_hop import two_hop_base  # noqa: E402

EXAMPLES = {"needle": needle_base, "two_hop": two_hop_base}
CALLS_PER_EXAMPLE_RUN = 18


def run(model: str, out: Path, mode: str, keeps: tuple[float, ...], display: str = "full") -> list[Path]:
    written: list[Path] = []
    for name, factory in EXAMPLES.items():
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
    ap.add_argument("--mode", default="head", choices=("head", "tail", "middle", "ends"))
    ap.add_argument("--keeps", type=float, nargs="+", default=[0.75, 0.5, 0.25, 0.1])
    ap.add_argument("--display", default="full", help="Inspect display mode (full, plain, none).")
    args = ap.parse_args()
    runs = len(set(args.keeps)) + 1
    total = runs * CALLS_PER_EXAMPLE_RUN * len(EXAMPLES)
    print(f"{len(EXAMPLES)} examples x {runs} runs x {CALLS_PER_EXAMPLE_RUN} samples = {total} model calls to {args.model}")
    for path in run(args.model, args.out, args.mode, tuple(args.keeps), args.display):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
