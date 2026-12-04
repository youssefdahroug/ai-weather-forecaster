"""24-hour-ahead temperature forecasting from 72 hours of hourly weather.

Baselines: persistence (tomorrow's hour = today's hour), 3-hour moving average,
and climatology (the training-period average for that hour of the year).
Model: dilated 1D CNN over the look-back window, 24 outputs.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import data

HERE = os.path.dirname(os.path.abspath(__file__))


class DilatedCNN(nn.Module):
    def __init__(self, n_feat, out_hours=24, ch=96, dropout=0.1):
        super().__init__()
        layers, c_in = [], n_feat
        for d in (1, 2, 4, 8):
            layers += [nn.Conv1d(c_in, ch, kernel_size=5, padding=2 * d, dilation=d),
                       nn.ReLU(), nn.Dropout(dropout)]
            c_in = ch
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * ch, 128), nn.ReLU(), nn.Linear(128, out_hours))

    def forward(self, x):
        h = self.body(x.transpose(1, 2))
        h = torch.cat([h[:, :, -1], h.mean(-1)], dim=1)
        return self.head(h)


def mae(pred, true):
    return float(np.abs(pred - true).mean())


def per_horizon(pred, true):
    e = np.abs(pred - true).mean(0)
    return {f"h{h+1}": round(float(e[h]), 3) for h in (0, 5, 11, 23)}


def climatology(d, mask):
    idx, starts = d["idx"], d["starts"]
    frame = pd.DataFrame({"doy": idx[starts].dayofyear, "hour": idx[starts].hour, "t": d["y_raw"][:, 0]})
    tbl = frame[mask].groupby(["doy", "hour"]).t.mean()
    overall = frame[mask].t.mean()
    out = []
    for i in range(len(starts)):
        row = []
        for h in range(d["y_raw"].shape[1]):
            ts = idx[starts[i]] + pd.Timedelta(hours=h)
            row.append(tbl.get((ts.dayofyear, ts.hour), overall))
        out.append(row)
    return np.array(out, dtype=np.float32)


def persistence(d):
    t, starts, H = d["t"], d["starts"], d["y_raw"].shape[1]
    return np.stack([t[s + np.arange(H) - 24] for s in starts]).astype(np.float32)


def moving_average(d, k=3):
    t, starts, H = d["t"], d["starts"], d["y_raw"].shape[1]
    m = np.array([t[s - k:s].mean() for s in starts], dtype=np.float32)
    return np.repeat(m[:, None], H, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", type=int, default=96)
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    d = data.build()
    tr, va, te = d["train"], d["val"], d["test"]
    Xn, y = d["Xn"], d["y"]
    tmu, tsd = d["tmu"], d["tsd"]
    print(d["meta"], flush=True)

    res = {"data": d["meta"], "horizon_hours": d["y_raw"].shape[1]}
    ytrue = d["y_raw"][te]

    for name, pred in [("persistence", persistence(d)[te]),
                       ("moving_average_3h", moving_average(d)[te]),
                       ("climatology", climatology(d, tr)[te])]:
        res[name] = {"mae": round(mae(pred, ytrue), 3), "per_horizon_mae": per_horizon(pred, ytrue)}
        print(name, res[name]["mae"], flush=True)

    torch.manual_seed(0); np.random.seed(0)
    model = DilatedCNN(Xn.shape[-1], d["y_raw"].shape[1], ch=args.ch)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.MSELoss()
    Xtr = torch.from_numpy(Xn[tr]); Ytr = torch.from_numpy(y[tr])
    Xva = torch.from_numpy(Xn[va]); Xte = torch.from_numpy(Xn[te])
    n = len(Xtr)
    best = {"val_mae": 1e9, "epoch": 0, "state": None}
    hist = []
    t0 = time.time()
    ck = os.path.join(HERE, "ckpt.pt")
    start_ep = 1
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False)
        if c["epoch"] < args.epochs and c["ch"] == args.ch:
            model.load_state_dict(c["state"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
            best = c["best"]; hist = c["hist"]; start_ep = c["epoch"] + 1
            print(f"resumed at epoch {c['epoch']} (best val MAE {best['val_mae']:.3f})", flush=True)
    for ep in range(start_ep, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, args.bs):
            idx = perm[s:s + args.bs]
            out = model(Xtr[idx])
            loss = lossf(out, Ytr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva).numpy() * tsd + tmu
        vmae = mae(pv, d["y_raw"][va])
        hist.append({"epoch": ep, "train_mse": round(tot / n, 5), "val_mae": round(vmae, 3)})
        print(f"epoch {ep:02d} mse {tot/n:.4f} val MAE {vmae:.3f}C ({time.time()-t0:.0f}s)", flush=True)
        if vmae < best["val_mae"]:
            best = {"val_mae": vmae, "epoch": ep, "state": {k: v.clone() for k, v in model.state_dict().items()}}
            torch.save({"state": best["state"], "ch": args.ch, "feat": Xn.shape[-1],
                        "out_hours": d["y_raw"].shape[1], "tmu": tmu, "tsd": tsd,
                        "epoch": ep, "val_mae": vmae}, os.path.join(HERE, "model.pt"))
        torch.save({"state": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "hist": hist, "ch": args.ch}, ck)
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            print("time budget reached", flush=True); break

    model.load_state_dict(best["state"]); model.eval()
    with torch.no_grad():
        pt = model(Xte).numpy() * tsd + tmu
    n_params = sum(p.numel() for p in model.parameters())
    res["cnn"] = {"mae": round(mae(pt, ytrue), 3), "per_horizon_mae": per_horizon(pt, ytrue),
                  "params": int(n_params), "channels": args.ch, "epochs": len(hist),
                  "best_epoch": best["epoch"], "val_mae": round(best["val_mae"], 3),
                  "seconds": round(time.time() - t0, 1)}
    res["improvement_vs_persistence_pct"] = round(100 * (1 - res["cnn"]["mae"] / res["persistence"]["mae"]), 1)
    res["improvement_vs_moving_average_pct"] = round(100 * (1 - res["cnn"]["mae"] / res["moving_average_3h"]["mae"]), 1)
    res["improvement_vs_climatology_pct"] = round(100 * (1 - res["cnn"]["mae"] / res["climatology"]["mae"]), 1)
    res["history"] = hist
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.save(os.path.join(HERE, "test_pred.npy"), pt)
    np.save(os.path.join(HERE, "test_true.npy"), ytrue)
    print(json.dumps({k: res[k] for k in ("persistence", "moving_average_3h", "climatology", "cnn",
                                          "improvement_vs_persistence_pct",
                                          "improvement_vs_moving_average_pct",
                                          "improvement_vs_climatology_pct")}, indent=2))


if __name__ == "__main__":
    main()
