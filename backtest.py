"""Rebuild a rolling one-day benchmark from the historical notebook's saved plot."""
import argparse
import csv
import itertools
import json
import math
from collections import deque
from datetime import date, timedelta
from pathlib import Path
from statistics import pstdev

import numpy as np
import torch
from statsmodels.tsa.arima.model import ARIMA
from torch import nn

TRAIN, VALID, TEST, WINDOW = 350, 60, 90, 30
ROOT = Path(__file__).resolve().parent


def series():
    """Read the embedded Plotly data as JSON. Never execute the notebook."""
    notebook = json.loads((ROOT / "historical/Final_Comparison.ipynb").read_text("utf8"))
    cell = notebook["cells"][7]
    html = next("".join(o["data"]["text/html"]) for o in cell["outputs"] if "data" in o)
    start = html.index("[{", html.index("Plotly.newPlot"))
    traces, _ = json.JSONDecoder().raw_decode(html[start:])
    dates, values = [], []
    for row, name, n in zip(traces, ("Train core", "Validation", "Test"),
                            (TRAIN, VALID, TEST), strict=True):
        if row["name"] != name or len(row["x"]) != n or len(row["y"]) != n:
            raise ValueError("Unexpected historical split")
        dates.extend(date.fromisoformat(d[:10]) for d in row["x"])
        values.extend(float(y) for y in row["y"])
    if any(b - a != timedelta(days=1) for a, b in zip(dates, dates[1:])):
        raise ValueError("Expected one observation per calendar day")
    if any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Log returns require positive finite observations")
    return dates, np.asarray(values)


class DeltaLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, batch_first=True)
        self.readout = nn.Linear(32, 1)

    def forward(self, x):
        states, _ = self.lstm(x)
        return self.readout(states[:, -1, :]).flatten()


def fit_delta(train, seed):
    torch.manual_seed(seed)
    dy = np.diff(train)
    mean, scale = dy.mean(), dy.std()
    if scale == 0:
        raise ValueError("Constant training differences")
    limits = np.quantile(dy, [.01, .99])
    samples = torch.tensor((dy - mean) / scale, dtype=torch.float32).unfold(0, WINDOW + 1, 1)
    model = DeltaLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(60):
        for ids in torch.randperm(len(samples)).split(32):
            batch = samples[ids]
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(batch[:, :-1, None]), batch[:, -1])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()

    @torch.no_grad()
    def predict(history):
        recent = np.diff(history[-WINDOW - 1:])
        x = torch.tensor((recent - mean) / scale, dtype=torch.float32)
        delta = model(x[None, :, None]).item() * scale + mean
        return float(history[-1] + np.clip(delta, *limits))

    return predict


def experts(y, seed):
    """Fit once. Update the ARIMA state only after each forecast is recorded."""
    train = y[:TRAIN]
    neural = fit_delta(train, seed)
    arima = ARIMA(np.diff(np.log(train)), order=(2, 0, 1), trend="c",
                  enforce_stationarity=False, enforce_invertibility=False).fit()
    if not arima.mle_retvals["converged"]:
        raise RuntimeError("ARIMA failed to converge")
    rows = []
    for i in range(TRAIN, len(y)):
        yesterday = y[i - 1]
        rows.append((yesterday * math.exp(arima.forecast(1)[0]), neural(y[:i])))
        arima = arima.extend([math.log(y[i] / yesterday)])
    return np.asarray(rows)


def blend(train, actual, forecasts, config):
    """Combine expert predictions, then observe this day's price."""
    decay, sharpness, smoothing, penalty = config
    variance_a = variance_l = 1.0
    bias = 0.0
    previous = train[-1]
    changes = deque(map(float, np.diff(train[-8:])), maxlen=7)
    output = []
    for (a, neural), observed in zip(forecasts, actual, strict=True):
        volatility = max(1e-6, pstdev(changes))
        gap = sharpness * (variance_l - variance_a)
        weight = 1 / (1 + math.exp(min(700., gap)))
        if abs(neural - a) > 2 * volatility:
            weight = max(0., weight - penalty)
        correction = max(-3 * volatility, min(bias, 3 * volatility))
        estimate = max(0., a + weight * (neural - a) + correction)
        output.append(estimate)
        variance_a = decay * variance_a + (1 - decay) * (observed - a) ** 2
        variance_l = decay * variance_l + (1 - decay) * (observed - neural) ** 2
        bias = smoothing * bias + (1 - smoothing) * (observed - estimate)
        changes.append(float(observed - previous))
        previous = observed
    return np.asarray(output)


def evaluate(y, seed=42):
    train, later = y[:TRAIN], y[TRAIN:]
    preds = experts(y, seed)
    grid = itertools.product((.80, .90, .95), (2., 4., 6., 8.),
                             (.50, .80, .90), (0., .05, .10, .15))

    def objective(config):
        error = blend(train, later[:VALID], preds[:VALID], config) - later[:VALID]
        return np.mean(error ** 2)

    selected = min(grid, key=objective)
    split = TRAIN + VALID
    return selected, {
        "Yesterday": y[split - 1:-1],
        "ARIMA": preds[VALID:, 0],
        "Delta-LSTM": preds[VALID:, 1],
        "Equal blend": preds[VALID:].mean(axis=1),
        "Kenshi": blend(train, later, preds, selected)[VALID:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path, help="Write per-day results to a new file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    dates, y = series()
    config, models = evaluate(y, args.seed)
    print(f"Seed {args.seed} | validation choice {config} | {dates[-TEST]} to {dates[-1]}")
    actual = y[-TEST:]
    for name, values in models.items():
        error = values - actual
        if not np.isfinite(error).all():
            raise ValueError(f"Non-finite forecast in {name}")
        print(f"{name:14} RMSE {np.sqrt(np.mean(error**2)):.5f}  MAE {np.abs(error).mean():.5f}")
    if args.csv:
        with args.csv.open("x", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["date", "actual", *models])
            writer.writerows(zip(dates[-TEST:], actual, *models.values(), strict=True))


if __name__ == "__main__":
    main()
