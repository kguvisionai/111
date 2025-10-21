"""Command line entry point for the Han River flood forecasting system."""

from __future__ import annotations

import argparse
import logging
import os
from datetime import timedelta
from pathlib import Path

from hanriver.config import StorageConfig, SystemConfig
from hanriver.data_fetcher import default_api_config
from hanriver.predictor import FloodForecastingPipeline

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key", help="Service key for KMA/HRFCO open APIs")
    parser.add_argument("--station-id", default="Banpo", help="Observation station identifier")
    parser.add_argument(
        "--history-hours",
        type=int,
        default=12,
        help="Number of hours of history to fetch for feature generation",
    )
    parser.add_argument(
        "--forecast-horizon",
        type=int,
        default=6,
        help="Forecast horizon in hours",
    )
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=Path("data"),
        help="Directory for persisting historical observations and models",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to export the prediction results as JSON",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> SystemConfig:
    api_key = args.api_key or os.getenv("KMA_API_KEY")
    if not api_key:
        raise SystemExit("API key must be provided via --api-key or KMA_API_KEY environment variable")

    api_config = default_api_config(api_key)
    api_config.station_id = args.station_id
    api_config.history_window = timedelta(hours=args.history_hours)
    api_config.forecast_horizon_hours = args.forecast_horizon

    storage_config = StorageConfig(root=args.storage_root)
    system_config = SystemConfig(api=api_config, storage=storage_config)
    return system_config


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))
    config = build_config(args)
    pipeline = FloodForecastingPipeline(config)

    if args.output:
        result = pipeline.run_and_export(args.output)
    else:
        result = pipeline.run_once()
    logger.info("Risk assessment: %s", result["risk_assessment"])


if __name__ == "__main__":
    main()
