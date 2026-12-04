"""Jena climate (2009-2016, 10-minute readings) -> hourly 24h-ahead temperature forecasting."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "jena_climate_2009_2016.csv")

FEATURES = ["T (degC)", "Tdew (degC)", "rh (%)", "p (mbar)", "wv (m/s)", "VPdef (mbar)", "sh (g/kg)"]
IN_HOURS = 72      # look-back window
OUT_HOURS = 24     # forecast horizon
STRIDE = 2         # hourly windows, subsampled by 2 to keep training fast


def load_hourly():
    df = pd.read_csv(CSV, parse_dates=["Date Time"], dayfirst=True)
    df = df.set_index("Date Time")
    hourly = df[FEATURES].resample("1h").mean().dropna()
    return hourly


def build():
    hourly = load_hourly()
    X = hourly[FEATURES].to_numpy(dtype=np.float32)
    t = hourly["T (degC)"].to_numpy(dtype=np.float32)
    idx = hourly.index

    # time-of-day and time-of-year features
    hour = idx.hour.to_numpy(dtype=np.float32)
    doy = idx.dayofyear.to_numpy(dtype=np.float32)
    X = np.concatenate([X,
                        np.sin(2 * np.pi * hour / 24)[:, None], np.cos(2 * np.pi * hour / 24)[:, None],
                        np.sin(2 * np.pi * doy / 365.25)[:, None], np.cos(2 * np.pi * doy / 365.25)[:, None]], axis=1)

    years = idx.year.to_numpy()
    n = len(X)
    starts = np.arange(IN_HOURS, n - OUT_HOURS, STRIDE)
    y = np.stack([t[s:s + OUT_HOURS] for s in starts])           # (N, 24)
    Xw = np.stack([X[s - IN_HOURS:s] for s in starts])           # (N, 72, F)
    y_year = years[starts]

    train = y_year <= 2013
    val = (y_year == 2014) | (y_year == 2015)
    test = y_year == 2016

    # normalisation from the training period only
    mu, sd = Xw[train].reshape(-1, Xw.shape[-1]).mean(0), Xw[train].reshape(-1, Xw.shape[-1]).std(0)
    sd[sd == 0] = 1.0
    tmu, tsd = float(y[train].mean()), float(y[train].std())
    Xn = (Xw - mu) / sd
    yn = (y - tmu) / tsd

    meta = dict(in_hours=IN_HOURS, out_hours=OUT_HOURS, stride=STRIDE,
                features=FEATURES + ["sin_hour", "cos_hour", "sin_doy", "cos_doy"],
                n_windows=int(n), n_train=int(train.sum()), n_val=int(val.sum()), n_test=int(test.sum()),
                t_mean=round(tmu, 3), t_std=round(tsd, 3),
                span=[str(idx[0]), str(idx[-1])],
                train_years="2009-2013", val_years="2014-2015", test_years="2016")
    return dict(Xn=Xn, y=yn, y_raw=y, t=t, starts=starts, years=y_year, idx=idx,
                train=train, val=val, test=test, tmu=tmu, tsd=tsd, mu=mu, sd=sd, meta=meta)


if __name__ == "__main__":
    d = build()
    print(d["meta"])
    print("X", d["Xn"].shape, "y", d["y"].shape)
