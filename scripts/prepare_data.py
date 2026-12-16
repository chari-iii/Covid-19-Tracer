"""Phase 1: Collect, clean, and run EDA on COVID-19 time-series, patient, and OWID datasets."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import RESULTS_DIR, ensure_directories
from src.data_cleaner import run_cleaning_pipeline
from src.data_collector import collect_datasets
from src.eda_analyzer import run_eda

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("scripts.prepare_data")


def run_prepare_data(fetch_online: bool = False, force_regenerate: bool = False) -> dict:
    """Execute Phase 1 data collection, cleaning, and exploratory analysis."""
    ensure_directories()
    logger.info("Collecting raw COVID-19 datasets...")
    raw_ts, raw_pat = collect_datasets(
        fetch_online=fetch_online,
        force_regenerate=force_regenerate,
    )

    logger.info("Cleaning and engineering features with Pandas and NumPy...")
    clean_ts, clean_pat, audit = run_cleaning_pipeline(raw_ts, raw_pat, save=True)

    logger.info("Running Exploratory Data Analysis...")
    eda = run_eda(clean_ts, clean_pat, save=True)

    try:
        from app.database import init_db, sync_datasets_to_mongodb

        init_db()
        mongo_counts = sync_datasets_to_mongodb()
        logger.info("Synced cleaned datasets to MongoDB: %s", mongo_counts)
    except Exception as exc:
        logger.warning("Skipping MongoDB dataset sync (%s)", exc)

    summary = {"cleaning_audit": audit, "eda_summary": eda}
    (RESULTS_DIR / "cleaning_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    logger.info("Phase 1 complete. Cleaned datasets saved to data/processed/.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Prepare and clean COVID-19 datasets.")
    parser.add_argument("--fetch-online", action="store_true", help="Refresh OWID online data.")
    parser.add_argument("--force-regenerate", action="store_true", help="Regenerate raw CSVs.")
    args = parser.parse_args()

    result = run_prepare_data(
        fetch_online=args.fetch_online,
        force_regenerate=args.force_regenerate,
    )
    print(json.dumps(result["cleaning_audit"], indent=2))


if __name__ == "__main__":
    main()
