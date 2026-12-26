"""Phase 8: validate the chosen model.

python src/evaluate.py          validation seasons only
python src/evaluate.py --final  also score 26/27 (do this ONCE, when the model is settled)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import models as m

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def chosen():
    return m.Blend(m.Goals(1.0, True), m.logistic(0.003))


def ranking_test(p, target, k=3):
    """Each week, compare the k highest and k lowest ranked matches."""
    week = p.Date.dt.to_period("W-MON")  # Tuesday to Monday
    rows = []
    for _, g in p.groupby(week):
        if len(g) < 2 * k:
            continue
        g = g.sort_values(target, ascending=False)
        hit = g.outcome.eq(target)
        rows.append((hit.head(k).mean(), hit.tail(k).mean(), hit.mean()))
    r = np.array(rows)
    gap = r[:, 0] - r[:, 1]
    boot = np.random.default_rng(0).choice(gap, (10000, len(gap))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    top, bottom, base = r.mean(axis=0)
    print(f"{target:8s} weeks={len(r)}  top {k}: {top:.3f}  bottom {k}: {bottom:.3f}  "
          f"all: {base:.3f}  gap {gap.mean():+.3f} (95% {lo:+.3f} to {hi:+.3f})")


def calibration_plot(p, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, c in zip(axes, m.CLASSES):
        bins = pd.qcut(p[c].rank(method="first"), 8, labels=False)
        g = p.assign(hit=p.outcome.eq(c)).groupby(bins)[[c, "hit"]].mean()
        se = np.sqrt(g.hit * (1 - g.hit) / (len(p) / 8))
        ax.errorbar(g[c], g.hit, yerr=2 * se, fmt="o")
        lo = min(g[c].min(), g.hit.min())
        hi = max(g[c].max(), g.hit.max())
        ax.plot([lo, hi], [lo, hi], "k--")
        ax.set(title=c, xlabel="predicted", ylabel="actual")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def report(data, season):
    train = data[(data.season >= m.TRAIN_FROM) & (data.season < season)]
    test = data[data.season == season].reset_index(drop=True)
    p = chosen().fit(train).predict(test)
    base = m.Constant().fit(train).predict(test)
    s, b = m.scores(p, test.outcome.to_numpy()), m.scores(base, test.outcome.to_numpy())
    print(f"{season}: log loss {s['log_loss']:.4f} (baseline {b['log_loss']:.4f})  "
          f"Brier {s['brier']:.4f} (baseline {b['brier']:.4f})")
    return p.assign(season=season, Date=test.Date, outcome=test.outcome)


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "processed" / "features.csv", parse_dates=["Date"])
    preds = pd.concat([report(data, s) for s in m.VALIDATE], ignore_index=True)
    print("\nRanking test")
    ranking_test(preds, "both")
    ranking_test(preds, "neither")
    print("\nRange of predictions")
    print(preds[m.CLASSES].quantile([.05, .5, .95]).round(3).to_string())
    calibration_plot(preds, OUT / "calibration.png")
    preds.to_csv(OUT / "validation_predictions.csv", index=False)

    if "--final" in sys.argv:
        print("\nFINAL TEST")
        final = report(data, m.TEST_SEASON)
        ranking_test(final, "both")
        ranking_test(final, "neither")


if __name__ == "__main__":
    main()