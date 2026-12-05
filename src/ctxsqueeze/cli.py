from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import build_report, build_report_csv, build_report_data


def main() -> int:
    ap = argparse.ArgumentParser(prog="ctxsqueeze", description="Report on Inspect logs produced with ctxsqueeze.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="Build a report from a log directory.")
    rp.add_argument("log_dir", type=Path)
    rp.add_argument("--group-by", help="Sample metadata key to group by (for example: category).")
    rp.add_argument("--scorer", help="Scorer name to read. Defaults to the first scorer on each sample.")
    rp.add_argument("--min-n", type=int, default=30, help="Flag cells with fewer samples than this.")
    rp.add_argument("--format", choices=("markdown", "json", "csv"), default="markdown", help="Output format (default markdown).")
    rp.add_argument("-o", "--out", type=Path, help="Write the report to this file instead of stdout.")
    args = ap.parse_args()
    if args.format == "json":
        report = json.dumps(build_report_data(args.log_dir, args.group_by, args.scorer, args.min_n), indent=2) + "\n"
    elif args.format == "csv":
        report = build_report_csv(args.log_dir, args.group_by, args.scorer, args.min_n)
    else:
        report = build_report(args.log_dir, args.group_by, args.scorer, args.min_n)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
