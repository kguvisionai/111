"""Feature engineering utilities for the flood forecasting pipeline."""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_supervised_sequences(
    observations: pd.DataFrame,
    sequence_length: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a multi-variate time series into supervised learning samples."""

    if len(observations) < sequence_length + horizon:
        raise ValueError("Not enough observations to create supervised samples")

    values = observations.values.astype("float32")
    x_sequences = []
    y_sequences = []
    for idx in range(len(values) - sequence_length - horizon + 1):
        x_sequences.append(values[idx : idx + sequence_length])
        y_sequences.append(values[idx + sequence_length : idx + sequence_length + horizon])
    x_arr = np.stack(x_sequences)
    y_arr = np.stack(y_sequences)
    return x_arr, y_arr


def create_statistical_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Create lagged and rolling features for gradient boosting models."""

    df = observations.copy()
    for column in df.columns:
        df[f"{column}_lag1"] = df[column].shift(1)
        df[f"{column}_lag2"] = df[column].shift(2)
        df[f"{column}_lag3"] = df[column].shift(3)
        df[f"{column}_roll_mean_3"] = df[column].rolling(window=3).mean()
        df[f"{column}_roll_std_3"] = df[column].rolling(window=3).std()
    df = df.dropna()
    return df


def latest_feature_vector(features: pd.DataFrame) -> Dict[str, float]:
    """Return the most recent feature vector as a dict for model inference."""

    if features.empty:
        raise ValueError("No features available for inference")
    latest = features.iloc[-1]
    return latest.to_dict()
