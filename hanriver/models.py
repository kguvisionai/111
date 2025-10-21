"""Forecasting models for the Han River flood prediction system."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

from .config import ModelConfig

logger = logging.getLogger(__name__)

try:  # Optional dependency
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover - torch not available during static analysis
    torch = None  # type: ignore
    nn = None  # type: ignore
    DataLoader = Dataset = None  # type: ignore

try:  # Optional dependency
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover
    LGBMRegressor = None  # type: ignore

try:  # Optional dependency
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None  # type: ignore

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor


if Dataset is not None:

    class SequenceDataset(Dataset):
        def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
            self.x = torch.tensor(x, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32)

        def __len__(self) -> int:  # type: ignore[override]
            return self.x.size(0)

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:  # type: ignore[override]
            return {"x": self.x[idx], "y": self.y[idx]}

else:  # pragma: no cover - torch missing

    class SequenceDataset:  # type: ignore[misc]
        def __init__(self, *_: np.ndarray) -> None:
            raise RuntimeError("PyTorch is required for sequence models")


class ConvLSTMNetwork(nn.Module):
    def __init__(self, input_dim: int, config: ModelConfig, horizon: int) -> None:
        super().__init__()
        hidden_channels = config.convlstm_channels
        kernel_size = config.convlstm_kernel_size
        self.conv = nn.Conv1d(
            in_channels=input_dim,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.lstm = nn.LSTM(
            input_size=hidden_channels,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(config.lstm_hidden_size, horizon * input_dim)
        self.input_dim = input_dim
        self.horizon = horizon

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, seq, features)
        x = x.transpose(1, 2)  # (batch, features, seq)
        conv_out = torch.relu(self.conv(x))  # (batch, hidden_channels, seq)
        conv_out = conv_out.transpose(1, 2)  # (batch, seq, hidden_channels)
        lstm_out, _ = self.lstm(conv_out)
        last_state = lstm_out[:, -1, :]
        out = self.fc(last_state)
        return out.view(-1, self.horizon, self.input_dim)


class LSTMNetwork(nn.Module):
    def __init__(self, input_dim: int, config: ModelConfig, horizon: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(config.lstm_hidden_size, horizon * input_dim)
        self.input_dim = input_dim
        self.horizon = horizon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        last_state = lstm_out[:, -1, :]
        out = self.fc(last_state)
        return out.view(-1, self.horizon, self.input_dim)


@dataclass
class TrainingConfig:
    epochs: int = 30
    learning_rate: float = 1e-3
    batch_size: int = 32
    weight_decay: float = 1e-5


class TorchForecaster:
    def __init__(
        self,
        network: nn.Module,
        training_config: Optional[TrainingConfig] = None,
        device: Optional[str] = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch must be installed to use TorchForecaster")
        self.network = network
        self.training_config = training_config or TrainingConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.network.to(self.device)

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        dataset = SequenceDataset(x, y)
        loader = DataLoader(dataset, batch_size=self.training_config.batch_size, shuffle=True)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
        )
        self.network.train()
        for epoch in range(self.training_config.epochs):
            epoch_loss = 0.0
            for batch in loader:
                inputs = batch["x"].to(self.device)
                targets = batch["y"].to(self.device)
                optimizer.zero_grad()
                outputs = self.network(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            logger.debug("Epoch %s loss %.4f", epoch + 1, epoch_loss / len(loader))

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.network.eval()
        with torch.no_grad():
            tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
            output = self.network(tensor)
            return output.cpu().numpy()

    def save(self, path: Path) -> None:
        torch.save(self.network.state_dict(), path)

    def load(self, path: Path) -> None:
        state_dict = torch.load(path, map_location=self.device)
        self.network.load_state_dict(state_dict)


class GradientBoostingForecaster:
    """Wrapper around gradient boosting models used for tabular features."""

    def __init__(self, model_type: str = "lgbm") -> None:
        self.model_type = model_type
        self.model: Optional[MultiOutputRegressor] = None

    def _create_estimator(self) -> MultiOutputRegressor:
        if self.model_type == "lgbm" and LGBMRegressor is not None:
            base = LGBMRegressor(n_estimators=400, learning_rate=0.05)
        elif self.model_type == "xgboost" and xgb is not None:
            base = xgb.XGBRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=4,
                objective="reg:squarederror",
            )
        else:
            base = HistGradientBoostingRegressor(max_depth=4)
        return MultiOutputRegressor(base)

    def fit(self, features: pd.DataFrame, targets: pd.DataFrame) -> None:
        estimator = self._create_estimator()
        estimator.fit(features.values, targets.values)
        self.model = estimator

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not fitted")
        return self.model.predict(features.values)

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Model is not fitted")
        joblib.dump(self.model, path)

    def load(self, path: Path) -> None:
        self.model = joblib.load(path)


class EnsembleAggregator:
    def __init__(self, weights: Dict[str, float]) -> None:
        self.weights = weights

    def aggregate(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        ensemble = None
        total_weight = 0.0
        for name, weight in self.weights.items():
            if name not in predictions:
                logger.warning("Missing prediction for model %s", name)
                continue
            if ensemble is None:
                ensemble = np.zeros_like(predictions[name])
            ensemble += predictions[name] * weight
            total_weight += weight
        if ensemble is None or total_weight == 0:
            raise ValueError("No predictions available for aggregation")
        return ensemble / total_weight
