# Kenshi · Can a forecast beat yesterday’s price?

Kenshi combines two one-day forecasts. An ARIMA model predicts a return and a
small PyTorch LSTM predicts a price change. The blend shifts toward the model
that has made smaller errors recently.

On the 90-day replay, Kenshi had a **mean absolute error of 0.873** compared
with **1.205** for carrying forward yesterday’s price. A simple 50/50 blend
was close at **0.901**. The gap between the two blends is the interesting part.

![Cumulative absolute error for the forecast, equal blend and persistence baseline](benchmark.svg)

## What went wrong in the first version?

The original notebooks let the gate see the target day's price change when
estimating volatility. Even the first forecast used an initial slice of future
observations. The scaler and checkpoint selection also overlapped the period
used to choose the blend. This makes the old scores unsuitable for a clean comparison.

The [current backtest](backtest.py) fits both experts using the first 350 days.
It then chooses the gate settings on the next 60 days. Each day, the gate sees
only the last seven **observed** changes. It records the forecast before
updating its weights and bias. The [tests](test_backtest.py) change current
and future prices and check that predictions already issued stay identical.

## Reproduce the run

Use Python 3.12 in a clean environment. The experiment runs on CPU. No notebook
kernel, cloud drive or pretrained weights are required.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python backtest.py --seed 42 --csv predictions42.csv
python backtest.py --seed 17
python backtest.py --seed 91
```

The optional CSV contains each date, actual value and all five forecasts. The
command refuses to overwrite an existing file. For a CPU-only PyTorch install,
install torch 2.8.0 from the PyTorch CPU index before the requirements step.

## Test results

The final 90 days run from 5 November 2025 through 2 February 2026. Lower values
are better. RMSE gives extra weight to large errors. MAE is the average
absolute miss in the original series units.

| Model | RMSE · seed 42 | MAE · seed 42 | RMSE · seed 17 | RMSE · seed 91 |
| --- | ---: | ---: | ---: | ---: |
| Yesterday | 1.57348 | 1.20511 | 1.57348 | 1.57348 |
| ARIMA | 1.20381 | 0.95153 | 1.20381 | 1.20381 |
| Delta-LSTM | 1.18358 | 0.92265 | 1.20603 | 1.19491 |
| Equal blend | 1.16485 | 0.90073 | 1.16918 | 1.16849 |
| **Kenshi** | **1.10876** | **0.87251** | **1.11719** | **1.12290** |

With seed 42 the adaptive blend beat the equal blend on 51 of 90 days.
With seed 91 it won on only 44, despite a lower overall RMSE. Its largest
absolute miss with seed 42 was 3.445 on 26 November.

## Experiment details and limits

- The loader reads the 500 consecutive values embedded in the saved split
  chart in [Final_Comparison.ipynb](historical/Final_Comparison.ipynb).
  It parses JSON and checks dates, sizes and positive prices. The original
  CSV and independent market provenance are unavailable here.
- ARIMA(2,0,1) uses log returns and updates its state after observing each
  outcome. The LSTM has 32 hidden units and uses 30 prior changes. Scaling and
  clipping thresholds are fitted on the training slice. The model trains for
  60 epochs with Adam and gradient clipping.
- The gate compares 144 configurations on validation RMSE. Its state carries
  into the test period. Repeating seeds measures training variability on one
  previously inspected series. A second market or time window would be needed
  to test generalization.
- [Historical files](historical/) preserve the original exploration and
  long-horizon scenarios. The results above come solely from the one-day
  Python backtest. The long-horizon CSV has no role in scoring.
