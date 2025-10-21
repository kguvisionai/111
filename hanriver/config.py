"""Configuration objects for the Han River flood forecasting system."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Dict, Optional


@dataclass
class APIEndpoint:
    """Definition of a remote API endpoint."""

    base_url: str
    params: Dict[str, str] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    timeout: int = 20


@dataclass
class HanRiverAPIConfig:
    """Configuration for upstream data sources."""

    rainfall: APIEndpoint
    water_level: APIEndpoint
    flow_velocity: APIEndpoint
    station_id: str = "Banpo"
    history_window: timedelta = timedelta(hours=12)
    forecast_horizon_hours: int = 6


@dataclass
class StorageConfig:
    """Configuration for local persistence."""

    root: Path = Path("data")
    observation_filename: str = "observations.csv"
    model_directory: Path = Path("models")

    def observation_path(self) -> Path:
        return self.root / self.observation_filename

    def ensure_directories(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.model_directory.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """Hyperparameters for each forecasting model."""

    sequence_length: int = 12
    lstm_hidden_size: int = 64
    lstm_layers: int = 2
    convlstm_channels: int = 32
    convlstm_kernel_size: int = 3
    gradient_boosting_estimators: int = 200


@dataclass
class SystemConfig:
    """Top level configuration for the flood forecasting pipeline."""

    api: HanRiverAPIConfig
    storage: StorageConfig = field(default_factory=StorageConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ensemble_weights: Optional[Dict[str, float]] = None

    def get_ensemble_weights(self) -> Dict[str, float]:
        default_weights = {
            "convlstm": 0.3,
            "lstm": 0.3,
            "lgbm": 0.2,
            "xgboost": 0.2,
        }
        if self.ensemble_weights is None:
            return default_weights
        weights = default_weights.copy()
        weights.update(self.ensemble_weights)
        return weights
