"""Refresh the live SHL data layer.

Usage:
  python scripts/refresh_live_data.py               # pages only (~20 requests)
  python scripts/refresh_live_data.py --check-links # also re-check all 377 snapshot URLs
  python scripts/refresh_live_data.py --check-links --report report.md --out new.json

Exits non-zero if the scraper's health check fails, i.e. SHL's site changed shape.
"""

import argparse
import logging
import sys
from pathlib import Path

from shl_rec.config import get_settings
from shl_rec.data import load_catalog
from shl_rec.live import LiveData, LiveFetcher, ScrapeError, drift_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-links", action="store_true", help="re-resolve all snapshot URLs")
    ap.add_argument("--out", type=Path, help="output path (default: overwrite committed file)")
    ap.add_argument("--report", type=Path, help="append a markdown drift report to this file")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    s = get_settings()
    catalog = load_catalog(s.catalog_path)
    previous = LiveData.load(s.live_data_path) if s.live_data_path.exists() else None

    try:
        new = LiveFetcher(delay_s=args.delay).refresh(catalog, previous, args.check_links)
    except ScrapeError as e:
        logging.error("Scraper health check failed: %s", e)
        return 1

    report = drift_report(previous, new, catalog)
    print(report)
    if args.report:
        with args.report.open("a", encoding="utf-8") as f:
            f.write(report)
    new.save(args.out or s.live_data_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
