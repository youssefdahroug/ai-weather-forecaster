"""Forecast the next 24 hours of temperature from the last 72 hours of weather.

Usage:
    python predict.py                        # latest hour in the dataset
    python predict.py --at "2016-12-31 06:00"
"""
import argparse, os
import numpy as np
import pandas as pd
import torch

import data
from train import DilatedCNN

HERE = os.path.dirname(os.path.abspath(__file__))


def load_model():
    ck = torch.load(os.path.join(HERE, "model.pt"), weights_only=False)
    model = DilatedCNN(ck["feat"], ck["out_hours"], ch=ck["ch"])
    model.load_state_dict(ck["state"]); model.eval()
    return model, ck


def window_at(hourly, when):
    idx = hourly.index.get_indexer([when], method="nearest")[0]
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--at", default=None, help="forecast start, e.g. '2016-12-31 06:00'")
    args = ap.parse_args()

    hourly = data.load_hourly()
    d = data.build()
    model, ck = load_model()
    tmu, tsd = ck["tmu"], ck["tsd"]

    when = pd.Timestamp(args.at) if args.at else hourly.index[-1]
    i = window_at(hourly, when)
    if i < data.IN_HOURS:
        raise SystemExit("not enough history before that timestamp")

    X = hourly[data.FEATURES].to_numpy(dtype=np.float32)
    hour = hourly.index.hour.to_numpy(dtype=np.float32)
    doy = hourly.index.dayofyear.to_numpy(dtype=np.float32)
    X = np.concatenate([X,
                        np.sin(2 * np.pi * hour / 24)[:, None], np.cos(2 * np.pi * hour / 24)[:, None],
                        np.sin(2 * np.pi * doy / 365.25)[:, None], np.cos(2 * np.pi * doy / 365.25)[:, None]], axis=1)
    # normalise with the training-period statistics stored by data.build()
    mu, sd = d["mu"], d["sd"]
    xw = ((X[i - data.IN_HOURS:i] - mu) / sd)[None].astype(np.float32)

    with torch.no_grad():
        pred = model(torch.from_numpy(xw)).numpy()[0] * tsd + tmu

    start = hourly.index[i]
    print(f"Forecast issued {start:%Y-%m-%d %H:%M} for the next 24 hours")
    print(f"{'time':<18}{'predicted':>10}{'actual':>10}")
    actual = hourly["T (degC)"].to_numpy()
    for h, p in enumerate(pred, start=1):
        ts = start + pd.Timedelta(hours=h)
        a = actual[i + h] if i + h < len(actual) else np.nan
        print(f"{ts:%Y-%m-%d %H:%M}   {p:6.1f}C   {a:6.1f}C")
    if i + 24 < len(actual):
        print(f"\nMAE over this window: {np.abs(pred - actual[i+1:i+25]).mean():.2f}C")


if __name__ == "__main__":
    main()
