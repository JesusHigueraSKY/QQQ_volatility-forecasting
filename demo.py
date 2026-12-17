"""Demo: give a date and get the model's 5-day volatility forecast for QQQ.

Usage:
    python demo.py                      # latest date in the data
    python demo.py --fecha 2025-04-02   # any trading day (YYYY-MM-DD)

If the date is a weekend or holiday, the last trading day before it is used.
"""
import argparse
import numpy as np
import pandas as pd
import torch
from modelo import cargar, predecir, W

ap = argparse.ArgumentParser(description="QQQ 5-day volatility forecast")
ap.add_argument("--fecha", help="Forecast date, YYYY-MM-DD")
args = ap.parse_args()

data = cargar()
first_ok = data.Date.iloc[W - 1].date()
last = data.Date.iloc[-1].date()

if args.fecha:
    try:
        f = pd.Timestamp(args.fecha)
    except ValueError:
        raise SystemExit("Invalid date. Use the format YYYY-MM-DD, e.g. 2025-04-02.")
    hit = np.flatnonzero(data.Date <= f)
    if len(hit) == 0 or hit[-1] < W - 1:
        raise SystemExit(f"The model needs 60 prior trading days. Use a date from {first_ok} to {last}.")
    i = int(hit[-1])
    if data.Date.iloc[i] != f:
        print(f"{f.date()} is not a trading day; using {data.Date.iloc[i].date()} instead.")
else:
    i = len(data) - 1

ck = torch.load("modelo_v1.pt", weights_only=True)
pred = predecir(data, ck, [i])[0]
row = data.iloc[i]
x_har = np.r_[1, row[["HAR_1", "HAR_5", "HAR_22"]].values.astype(float)]
har = np.exp(x_har @ np.array(ck["har_beta"])) * ck["har_smear"]

print(f"\nINPUT: 60 trading days ending {row.Date.date()} (11 features per day)")
print("Last 5 days:")
print(data.iloc[i - 4:i + 1][["Date", "Close", "High", "Low", "Volume", "Log_Return"]].to_string(index=False))
print("\nOUTPUT: expected annualized volatility over the next 5 trading days")
print(f"  LSTM:     {pred:.1%}")
print(f"  HAR-RV:   {har:.1%}")
if np.isnan(row.Target):
    print("  Realized: not available yet")
else:
    print(f"  Realized: {row.Target:.1%}")
