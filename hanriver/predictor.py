"""High-level orchestration for Han River flood forecasting."""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from .config import StorageConfig, SystemConfig
from .data_fetcher import RealTimeDataFetcher
from .feature_engineering import create_statistical_features, generate_supervised_sequences
from .models import (
    ConvLSTMNetwork,
    EnsembleAggregator,
    GradientBoostingForecaster,
    LSTMNetwork,
    TorchForecaster,
)

logger = logging.getLogger(__name__)

TARGET_COLUMNS = ["rainfall", "water_level", "flow_velocity"]

BANPO_ALERT_LEVEL = 16.5
BANPO_WARNING_LEVEL = 17.5
BANPO_DANGER_LEVEL = 18.3


class ObservationStore:
    """Persist and retrieve observation history."""

    def __init__(self, config: StorageConfig) -> None:
        self.config = config
        self.config.ensure_directories()

    def load(self) -> pd.DataFrame:
        path = self.config.observation_path()
        if not path.exists():
            return pd.DataFrame(columns=TARGET_COLUMNS)
        df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
        df = df.sort_index()
        return df

    def save(self, observations: pd.DataFrame) -> None:
        path = self.config.observation_path()
        observations.sort_index().to_csv(path, index_label="timestamp")

    def update(self, new_observations: pd.DataFrame) -> pd.DataFrame:
        existing = self.load()
        combined = pd.concat([existing, new_observations], axis=0)
        combined = combined[~combined.index.duplicated(keep="last")]
        combined = combined.sort_index()
        self.save(combined)
        return combined


class FloodForecastingPipeline:
    def __init__(self, config: SystemConfig) -> None:
        self.config = config
        self.fetcher = RealTimeDataFetcher(config.api)
        self.store = ObservationStore(config.storage)
        self.ensemble = EnsembleAggregator(config.get_ensemble_weights())
        self.sequence_models: Dict[str, TorchForecaster] = {}
        self.tabular_models: Dict[str, GradientBoostingForecaster] = {}

    def _resample(self, observations: pd.DataFrame) -> pd.DataFrame:
        observations = observations.copy()
        observations = observations.resample("10T").mean().interpolate(limit_direction="both")
        observations = observations[TARGET_COLUMNS]
        return observations

    def _prepare_sequence_data(self, observations: pd.DataFrame) -> Dict[str, np.ndarray]:
        sequence_length = self.config.model.sequence_length
        horizon = self.config.api.forecast_horizon_hours
        x_seq, y_seq = generate_supervised_sequences(observations, sequence_length, horizon)
        return {"x": x_seq, "y": y_seq}

    def _prepare_tabular_data(self, observations: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        horizon = self.config.api.forecast_horizon_hours
        features = create_statistical_features(observations)
        target_frames = []
        for step in range(1, horizon + 1):
            shifted = observations.shift(-step)
            shifted.columns = [f"{col}_t+{step}" for col in observations.columns]
            target_frames.append(shifted)
        targets = pd.concat(target_frames, axis=1).dropna()
        aligned_index = features.index.intersection(targets.index)
        features = features.loc[aligned_index]
        targets = targets.loc[aligned_index]
        return {"features": features, "targets": targets}

    def _ensure_sequence_models(self, observations: pd.DataFrame) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:  # pragma: no cover
            logger.warning("Skipping sequence models because PyTorch is not available")
            return

        horizon = self.config.api.forecast_horizon_hours
        input_dim = len(TARGET_COLUMNS)
        try:
            seq_data = self._prepare_sequence_data(observations)
        except ValueError as exc:
            logger.warning("Skipping sequence model training: %s", exc)
            return
        x_seq = seq_data["x"]
        y_seq = seq_data["y"]
        if len(x_seq) == 0:
            raise ValueError("Insufficient sequence data for training")

        convlstm_path = self.config.storage.model_directory / "convlstm.pt"
        lstm_path = self.config.storage.model_directory / "lstm.pt"

        convlstm = TorchForecaster(ConvLSTMNetwork(input_dim, self.config.model, horizon))
        lstm = TorchForecaster(LSTMNetwork(input_dim, self.config.model, horizon))

        if convlstm_path.exists():
            convlstm.load(convlstm_path)
        else:
            convlstm.fit(x_seq, y_seq)
            convlstm.save(convlstm_path)

        if lstm_path.exists():
            lstm.load(lstm_path)
        else:
            lstm.fit(x_seq, y_seq)
            lstm.save(lstm_path)

        self.sequence_models["convlstm"] = convlstm
        self.sequence_models["lstm"] = lstm

    def _ensure_tabular_models(self, observations: pd.DataFrame) -> None:
        try:
            tabular_data = self._prepare_tabular_data(observations)
        except ValueError as exc:
            logger.warning("Skipping tabular model training: %s", exc)
            return
        features = tabular_data["features"]
        targets = tabular_data["targets"]
        if features.empty:
            logger.warning("Skipping tabular models due to insufficient features")
            return

        for name in ("lgbm", "xgboost"):
            model = GradientBoostingForecaster(model_type=name)
            path = self.config.storage.model_directory / f"{name}.joblib"
            if path.exists():
                model.load(path)
            else:
                model.fit(features, targets)
                model.save(path)
            self.tabular_models[name] = model

    def _predict_sequence_models(self, observations: pd.DataFrame) -> Dict[str, np.ndarray]:
        sequence_length = self.config.model.sequence_length
        horizon = self.config.api.forecast_horizon_hours
        if len(observations) < sequence_length:
            logger.warning("Not enough data points for sequence model inference")
            return {}
        latest_sequence = observations.iloc[-sequence_length:].values[np.newaxis, :, :].astype("float32")
        predictions: Dict[str, np.ndarray] = {}
        for name, model in self.sequence_models.items():
            preds = model.predict(latest_sequence)[0]
            predictions[name] = preds
        if predictions:
            logger.debug("Sequence model predictions: %s", predictions)
        return predictions

    def _predict_tabular_models(self, observations: pd.DataFrame) -> Dict[str, np.ndarray]:
        features = create_statistical_features(observations).tail(1)
        if features.empty:
            logger.warning("Not enough feature data for tabular model inference")
            return {}
        predictions: Dict[str, np.ndarray] = {}
        for name, model in self.tabular_models.items():
            preds = model.predict(features)
            preds = preds.reshape(-1, self.config.api.forecast_horizon_hours, len(TARGET_COLUMNS))[0]
            predictions[name] = preds
        if predictions:
            logger.debug("Tabular model predictions: %s", predictions)
        return predictions

    def _evaluate_risk(self, forecast: np.ndarray, latest_observation: pd.Series) -> Dict[str, float]:
        max_water_level = forecast[:, TARGET_COLUMNS.index("water_level")].max()
        rainfall_intensity = forecast[:, TARGET_COLUMNS.index("rainfall")].max()
        baseline_level = latest_observation["water_level"]

        severity = "normal"
        if max_water_level >= BANPO_DANGER_LEVEL:
            severity = "danger"
        elif max_water_level >= BANPO_WARNING_LEVEL:
            severity = "warning"
        elif max_water_level >= BANPO_ALERT_LEVEL:
            severity = "watch"

        flood_probability = 1 / (1 + np.exp(-1.2 * (max_water_level - BANPO_ALERT_LEVEL)))
        inundation_depth = max(0.0, max_water_level - BANPO_ALERT_LEVEL)
        trend = max_water_level - baseline_level

        return {
            "severity": severity,
            "flood_probability": float(np.clip(flood_probability, 0.0, 1.0)),
            "expected_max_water_level": float(max_water_level),
            "expected_rainfall_intensity": float(rainfall_intensity),
            "inundation_depth_estimate": float(inundation_depth),
            "water_level_trend": float(trend),
        }

    def run_once(self) -> Dict[str, object]:
        fresh_observations = self.fetcher.fetch_observations()
        fresh_observations = self._resample(fresh_observations)
        history = self.store.update(fresh_observations)

        # Use at most 7 days of history for training to limit compute
        cutoff = history.index.max() - timedelta(days=7)
        history = history[history.index >= cutoff]

        self._ensure_sequence_models(history)
        self._ensure_tabular_models(history)

        predictions = {}
        predictions.update(self._predict_sequence_models(history))
        predictions.update(self._predict_tabular_models(history))

        if not predictions:
            raise RuntimeError(
                "No predictions were generated. Ensure sufficient data and model dependencies are available."
            )

        ensemble_forecast = self.ensemble.aggregate(predictions)
        latest_observation = history.iloc[-1]
        risk = self._evaluate_risk(ensemble_forecast, latest_observation)

        return {
            "generated_at": history.index.max().isoformat(),
            "latest_observation": latest_observation.to_dict(),
            "model_forecasts": {
                name: preds.tolist() for name, preds in predictions.items()
            },
            "ensemble_forecast": ensemble_forecast.tolist(),
            "risk_assessment": risk,
        }

    def run_and_export(self, output_path: Path) -> Dict[str, object]:
        result = self.run_once()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        logger.info("Wrote forecast output to %s", output_path)
        return result
