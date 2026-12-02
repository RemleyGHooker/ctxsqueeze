from __future__ import annotations

import argparse
from pathlib import Path

from .report import build_report


def main() -> int:
    ap = argparse.ArgumentParser(prog="ctxsqueeze", description="Report on Inspect logs produced with ctxsqueeze.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="Build a markdown report from a log directory.")
    rp.add_argument("log_dir", type=Path)
    rp.add_argument("--group-by", help="Sample metadata key to group by (for example: category).")
    rp.add_argument("--scorer", help="Scorer name to read. Defaults to the first scorer on each sample.")
    rp.add_argument("--min-n", type=int, default=30, help="Flag cells with fewer samples than this.")
    rp.add_argument("-o", "--out", type=Path, help="Write the report to this file instead of stdout.")
    args = ap.parse_args()
    report = build_report(args.log_dir, args.group_by, args.scorer, args.min_n)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
