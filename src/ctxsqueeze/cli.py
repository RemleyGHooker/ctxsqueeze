from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .report import NO_LOGS, build_report, build_report_csv, build_report_data, no_scores_message


def main() -> int:
    ap = argparse.ArgumentParser(prog="ctxsqueeze", description="Report on Inspect logs produced with ctxsqueeze.")
    ap.add_argument("--version", action="version", version=f"ctxsqueeze {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="Build a report from a log directory.")
    rp.add_argument("log_dir", type=Path)
    rp.add_argument("--group-by", help="Sample metadata key to group by (for example: category).")
    rp.add_argument("--scorer", help="Scorer name to read. Defaults to the first scorer on each sample.")
    rp.add_argument("--min-n", type=int, default=30, help="Flag cells with fewer samples than this (default 30).")
    rp.add_argument("--format", choices=("markdown", "json", "csv"), default="markdown", help="Output format (default markdown).")
    rp.add_argument("-o", "--out", type=Path, help="Write the report to this file instead of stdout.")
    args = ap.parse_args()
    data = build_report_data(args.log_dir, args.group_by, args.scorer, args.min_n)
    if not data["cells"]:  # nothing to report: say why and fail, in every format
        print(NO_LOGS if not data["runs"] else no_scores_message(data, args.scorer), file=sys.stderr)
        return 1
    if args.format == "json":
        report = json.dumps(data, indent=2) + "\n"
    elif args.format == "csv":
        report = build_report_csv(args.log_dir, args.group_by, args.scorer, args.min_n, data=data)
    else:
        report = build_report(args.log_dir, args.group_by, args.scorer, args.min_n, data=data)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
