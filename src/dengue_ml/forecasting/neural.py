"""Compact pooled direct PyTorch models. Only observed histories enter the inputs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from dengue_ml.forecasting.train_lgbm import calendar_split, direct_frame

# These contiguous observations are present on an ordinary production feature row.
WINDOW = ("cases_lag_4", "cases_lag_3", "cases_lag_2", "cases_lag_1", "cases")
LENGTH = len(WINDOW)


class DLinear(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.trend = nn.Linear(LENGTH, horizon)
        self.seasonal = nn.Linear(LENGTH, horizon)

    def forward(self, x):
        padded = F.pad(x[:, None], (1, 1), mode="replicate")
        trend = F.avg_pool1d(padded, 3, stride=1).squeeze(1)
        return self.trend(trend) + self.seasonal(x - trend)


class NHits(nn.Module):
    """Residual backcasts, multi-rate max pooling and hierarchical forecast knots."""

    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon
        self.blocks = nn.ModuleList()
        for stride in (3, 2, 1):
            self.blocks.append(nn.Sequential(
                nn.MaxPool1d(stride, ceil_mode=True), nn.Flatten(),
                nn.Linear((LENGTH + stride - 1) // stride, 32), nn.ReLU(),
                nn.Linear(32, 32), nn.ReLU(),
                nn.Linear(32, LENGTH + max(1, horizon // stride)),
            ))

    def forward(self, x):
        forecast = x.new_zeros((len(x), self.horizon))
        for block in self.blocks:
            theta = block(x[:, None])
            x = x - theta[:, :LENGTH]
            forecast = forecast + F.interpolate(
                theta[:, None, LENGTH:], size=self.horizon, mode="linear", align_corners=False
            ).squeeze(1)
        return forecast


class DirectNet(nn.Module):
    def __init__(self, name, horizon, n_weather):
        super().__init__()
        self.base = (DLinear if name == "dlinear" else NHits)(horizon)
        self.weather = nn.Linear(n_weather, horizon, bias=False) if n_weather else None

    def forward(self, x):
        out = self.base(x[:, :LENGTH])
        if self.weather is not None:
            out = out + self.weather(x[:, LENGTH:])
        return out


@dataclass
class NeuralModel:
    network: DirectNet
    features: tuple[str, ...]

    @torch.no_grad()
    def predict(self, rows):
        x, level = _inputs(rows, self.features)
        return (self.network(x) + level).numpy()


def _inputs(rows, features):
    x = torch.tensor(np.array(rows[list(features)].to_numpy(dtype=np.float32), copy=True))
    level = x[:, LENGTH - 1:LENGTH].clone()
    x[:, :LENGTH] -= level
    x[:, LENGTH:] /= 100
    return x, level


def fit_neural(name, panel: pd.DataFrame, horizon, *, weather=(), epochs=30, seed=42):
    features = WINDOW + weather
    frame = panel.reset_index(drop=True).copy()
    labels = []
    for h in range(1, horizon + 1):
        target = direct_frame(panel, h)
        frame[f"y_{h}"] = target.y_future
        labels.append(f"y_{h}")
    frame["target_date"] = frame.start_date + pd.Timedelta(weeks=horizon)
    frame = frame.dropna(subset=[*features, *labels])
    if len(frame) < 20 or epochs < 1:
        raise ValueError("Need at least 20 complete sequences and one epoch")
    fit, valid = calendar_split(frame)
    x, level = _inputs(frame, features)
    y = torch.tensor(np.array(frame[labels].to_numpy(dtype=np.float32), copy=True)) - level
    fit = torch.as_tensor(np.array(fit, dtype=bool, copy=True))
    valid = torch.as_tensor(np.array(valid, dtype=bool, copy=True))
    x_fit, y_fit, x_val, y_val = x[fit], y[fit], x[valid], y[valid]

    def initialize():
        torch.manual_seed(seed)
        model = DirectNet(name, horizon, len(weather))
        return model, torch.optim.Adam(model.parameters(), lr=0.01)

    def step():
        optimizer.zero_grad()
        F.l1_loss(model(x_fit), y_fit).backward()
        optimizer.step()

    with torch.random.fork_rng(devices=[]):
        model, optimizer = initialize()
        best_error, best_epoch = float("inf"), 1
        for epoch in range(1, epochs + 1):
            step()
            with torch.no_grad():
                error = F.l1_loss(model(x_val), y_val).item()
            if error < best_error:
                best_error, best_epoch = error, epoch
            elif epoch - best_epoch >= 5:
                break
        model, optimizer = initialize()
        x_fit, y_fit = x, y
        for _ in range(best_epoch):
            step()
    return NeuralModel(model.eval(), features)
