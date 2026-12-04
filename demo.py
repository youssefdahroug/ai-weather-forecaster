"""Render demo.png: a dark card with the metric table, one 24-hour forecast and the error curve."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

import data

HERE = os.path.dirname(os.path.abspath(__file__))
BG, FG, DIM = "#0d1117", "#e6edf3", "#8b949e"
ACC, WARN = "#39d353", "#f0883e"


def main():
    res = json.load(open(os.path.join(HERE, "results.json")))
    d = data.build()
    try:
        pred = np.load(os.path.join(HERE, "test_pred.npy"))
        true = np.load(os.path.join(HERE, "test_true.npy"))
    except FileNotFoundError:
        # predictions are not committed, so rebuild them from model.pt
        import torch
        from train import DilatedCNN
        ck = torch.load(os.path.join(HERE, "model.pt"), weights_only=False)
        m = DilatedCNN(ck["feat"], ck["out_hours"], ch=ck["ch"])
        m.load_state_dict(ck["state"]); m.eval()
        with torch.no_grad():
            pred = m(torch.from_numpy(d["Xn"][d["test"]])).numpy() * ck["tsd"] + ck["tmu"]
        true = d["y_raw"][d["test"]]
    test_starts = d["starts"][d["test"]]
    # pick a typical test window: median-sized error with a visible day-night swing
    errs = np.abs(pred - true).mean(1)
    swing = true.max(1) - true.min(1)
    cand = np.where(swing > 6.0)[0]
    order = cand[np.argsort(errs[cand])]
    i = int(order[len(order) // 2])

    fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.02, 1.28], height_ratios=[1, 1],
                           left=0.045, right=0.965, top=0.86, bottom=0.09,
                           wspace=0.22, hspace=0.42)

    fig.text(0.045, 0.945, "AI WEATHER FORECASTER", color=FG, fontsize=25, fontweight="bold",
             family="DejaVu Sans Mono")
    fig.text(0.045, 0.895, "24-hour temperature forecast from the previous 72 hours of weather",
             color=DIM, fontsize=13, family="DejaVu Sans Mono")
    fig.text(0.955, 0.945, "Day 10", color=ACC, fontsize=15, ha="right", fontweight="bold",
             family="DejaVu Sans Mono")

    # ---------- metric table ----------
    ax = fig.add_subplot(gs[:, 0]); ax.axis("off")
    ax.set_facecolor(BG)
    rows = [
        ("Dilated CNN (ours)", res["cnn"]["mae"], ACC, ""),
        ("Yesterday's weather", res["persistence"]["mae"], FG, "persistence"),
        ("Last 3 hours, held", res["moving_average_3h"]["mae"], FG, "moving average"),
        ("Seasonal average", res["climatology"]["mae"], FG, "climatology"),
    ]
    y = 0.95
    ax.text(0.0, y, "MEAN ABSOLUTE ERROR OVER 24 HOURS", color=DIM, fontsize=10.5,
            family="DejaVu Sans Mono", transform=ax.transAxes)
    y -= 0.075
    for name, mae, col, sub in rows:
        ax.text(0.0, y, name, color=col, fontsize=12.5, family="DejaVu Sans Mono",
                fontweight="bold" if col == ACC else "normal", transform=ax.transAxes)
        ax.text(1.0, y, f"{mae:.2f} C", color=col, fontsize=15, ha="right",
                fontweight="bold", family="DejaVu Sans Mono", transform=ax.transAxes)
        if sub:
            ax.text(0.0, y - 0.038, sub, color=DIM, fontsize=9, family="DejaVu Sans Mono",
                    transform=ax.transAxes)
        y -= 0.105 if sub else 0.085

    y -= 0.02
    ax.text(0.0, y, "OUR ERROR IS LOWER BY", color=DIM, fontsize=10.5, family="DejaVu Sans Mono",
            transform=ax.transAxes)
    y -= 0.07
    for label, key in [("vs yesterday's weather", "improvement_vs_persistence_pct"),
                       ("vs last-3-hours held", "improvement_vs_moving_average_pct"),
                       ("vs seasonal average", "improvement_vs_climatology_pct")]:
        ax.text(0.0, y, label, color=FG, fontsize=11.5, family="DejaVu Sans Mono", transform=ax.transAxes)
        ax.text(1.0, y, f"-{res[key]:.1f}%", color=ACC, fontsize=13, ha="right",
                fontweight="bold", family="DejaVu Sans Mono", transform=ax.transAxes)
        y -= 0.062
    y -= 0.03
    ax.text(0.0, y, f"{res['cnn']['params']:,} parameters  |  {res['cnn']['epochs']} epochs  |  CPU",
            color=DIM, fontsize=9.5, family="DejaVu Sans Mono", transform=ax.transAxes)
    ax.text(0.0, y - 0.045, "Jena Climate, 2009-2016: 70,080 hourly readings",
            color=DIM, fontsize=9.5, family="DejaVu Sans Mono", transform=ax.transAxes)
    ax.text(0.0, y - 0.09, "Trained 2009-2013, validated 2014-15, tested 2016",
            color=DIM, fontsize=9.5, family="DejaVu Sans Mono", transform=ax.transAxes)
    ax.text(0.0, y - 0.135, f"test set: {res['data']['n_test']:,} windows the model never saw",
            color=DIM, fontsize=9.5, family="DejaVu Sans Mono", transform=ax.transAxes)

    # ---------- one forecast ----------
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#161b22")
    hours = np.arange(1, 25)
    ax1.plot(hours, true[i], color=FG, lw=2.2, marker="o", ms=3.2, label="actual")
    ax1.plot(hours, pred[i], color=ACC, lw=2.4, marker="o", ms=3.2, label="forecast")
    ts = d["idx"][int(test_starts[i])]
    ax1.set_title("one typical test day: " + ts.strftime("%d %b %Y %H:%M") + " + 24h", color=FG, fontsize=11.5,
                  family="DejaVu Sans Mono", loc="left", pad=8)
    ax1.set_xlabel("hours ahead", color=DIM, fontsize=9, family="DejaVu Sans Mono")
    ax1.set_ylabel("temperature (C)", color=DIM, fontsize=9, family="DejaVu Sans Mono")
    ax1.tick_params(colors=DIM, labelsize=8.5)
    for s in ax1.spines.values():
        s.set_color("#30363d")
    ax1.grid(alpha=0.18, color=DIM)
    leg = ax1.legend(loc="upper right", fontsize=9, facecolor="#161b22", edgecolor="#30363d")
    for t in leg.get_texts():
        t.set_color(FG); t.set_family("DejaVu Sans Mono")

    # ---------- error by horizon ----------
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.set_facecolor("#161b22")
    err = np.abs(pred - true).mean(0)
    perr = np.abs(pred - true)
    ax2.plot(hours, perr.mean(0), color=ACC, lw=2.4, label="our CNN")
    pers = np.abs(d["t"][test_starts[:, None] + np.arange(24)[None, :] - 24] - true)
    ax2.plot(hours, pers.mean(0), color=WARN, lw=2.0, ls="--", label="yesterday's weather")
    ax2.set_title("error by how far ahead we look", color=FG, fontsize=11.5,
                  family="DejaVu Sans Mono", loc="left", pad=8)
    ax2.set_xlabel("hours ahead", color=DIM, fontsize=9, family="DejaVu Sans Mono")
    ax2.set_ylabel("mean absolute error (C)", color=DIM, fontsize=9, family="DejaVu Sans Mono")
    ax2.tick_params(colors=DIM, labelsize=8.5)
    for s in ax2.spines.values():
        s.set_color("#30363d")
    ax2.grid(alpha=0.18, color=DIM)
    leg = ax2.legend(loc="upper left", fontsize=9, facecolor="#161b22", edgecolor="#30363d")
    for t in leg.get_texts():
        t.set_color(FG); t.set_family("DejaVu Sans Mono")

    out = os.path.join(HERE, "demo.png")
    fig.savefig(out, facecolor=BG)
    print("saved", out, f"window {ts}")
    print("overall MAE", round(float(np.abs(pred - true).mean()), 3))


if __name__ == "__main__":
    main()
