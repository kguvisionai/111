"""Real-time data acquisition for Han River flood forecasting."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
import requests

from .config import APIEndpoint, HanRiverAPIConfig

logger = logging.getLogger(__name__)


@dataclass
class Observation:
    """Single time step observation."""

    timestamp: datetime
    rainfall_mm: float
    water_level_m: float
    flow_velocity_ms: float


class RealTimeDataFetcher:
    """Fetches real-time hydrological and meteorological data."""

    def __init__(self, config: HanRiverAPIConfig) -> None:
        self.config = config

    def _fetch(self, endpoint: APIEndpoint, params: Optional[Dict[str, str]] = None) -> Dict:
        request_params = endpoint.params.copy()
        if params:
            request_params.update(params)
        logger.debug("Requesting %s with params %s", endpoint.base_url, request_params)
        response = requests.get(
            endpoint.base_url,
            params=request_params,
            headers=endpoint.headers,
            timeout=endpoint.timeout,
        )
        response.raise_for_status()
        return response.json()

    def _parse_timeseries(self, payload: Dict, value_key: str) -> pd.DataFrame:
        records: List[Dict] = payload.get("data", [])
        if not records:
            raise ValueError("No data returned from upstream service")
        df = pd.DataFrame(records)
        if "timestamp" not in df.columns:
            if {"date", "time"}.issubset(df.columns):
                df["timestamp"] = pd.to_datetime(
                    df["date"] + df["time"], format="%Y%m%d%H%M"
                )
            else:
                raise ValueError("Unsupported payload format: missing timestamp fields")
        df[value_key] = pd.to_numeric(df[value_key], errors="coerce")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()
        return df[[value_key]].rename(columns={value_key: value_key})

    def fetch_rainfall(self, start: datetime, end: datetime) -> pd.DataFrame:
        payload = self._fetch(
            self.config.rainfall,
            {
                "stnId": self.config.station_id,
                "from": start.strftime("%Y%m%d%H%M"),
                "to": end.strftime("%Y%m%d%H%M"),
            },
        )
        return self._parse_timeseries(payload, "rainfall")

    def fetch_water_level(self, start: datetime, end: datetime) -> pd.DataFrame:
        payload = self._fetch(
            self.config.water_level,
            {
                "stnId": self.config.station_id,
                "from": start.strftime("%Y%m%d%H%M"),
                "to": end.strftime("%Y%m%d%H%M"),
            },
        )
        return self._parse_timeseries(payload, "water_level")

    def fetch_flow_velocity(self, start: datetime, end: datetime) -> pd.DataFrame:
        payload = self._fetch(
            self.config.flow_velocity,
            {
                "stnId": self.config.station_id,
                "from": start.strftime("%Y%m%d%H%M"),
                "to": end.strftime("%Y%m%d%H%M"),
            },
        )
        return self._parse_timeseries(payload, "flow_velocity")

    def fetch_observations(self) -> pd.DataFrame:
        end = datetime.now(timezone.utc)
        start = end - self.config.history_window
        rainfall = self.fetch_rainfall(start, end)
        water_level = self.fetch_water_level(start, end)
        flow_velocity = self.fetch_flow_velocity(start, end)
        df = (
            rainfall.join(water_level, how="outer")
            .join(flow_velocity, how="outer")
            .sort_index()
            .interpolate(limit_direction="both")
        )
        df.index.name = "timestamp"
        return df


def default_api_config(api_key: str) -> HanRiverAPIConfig:
    base_params = {"serviceKey": api_key, "dataType": "JSON"}
    return HanRiverAPIConfig(
        rainfall=APIEndpoint(
            base_url="https://apihub.kma.go.kr/api/rainfall/ultrashort", params=base_params
        ),
        water_level=APIEndpoint(
            base_url="https://api.hrfco.go.kr/waterlevel/realtime", params=base_params
        ),
        flow_velocity=APIEndpoint(
            base_url="https://api.hrfco.go.kr/flow/realtime", params=base_params
        ),
    )
