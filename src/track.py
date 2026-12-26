"""Score saved predictions against real results: python src/track.py"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import features
import models


def main() -> None:
    logs = []
    for path in sorted((models.ROOT / "outputs").glob("predictions_*.csv")):
        saved = datetime.strptime(path.stem, "predictions_%Y%m%d_%H%M%S")
        logs.append(pd.read_csv(path, parse_dates=["Date"]).assign(saved=saved))
    if not logs:
        print("No saved predictions yet.")
        return

    matches = features.load_matches()
    logs = pd.concat(logs)
    logs["season"] = logs.Date.dt.year - (logs.Date.dt.month < 7)
    m = logs.drop(columns="Date").merge(
        matches[["season", "HomeTeam", "AwayTeam", "Date", "outcome"]],
        on=["season", "HomeTeam", "AwayTeam"])
    # count only predictions saved before noon on the day of the match
    m = m[m.saved < m.Date + timedelta(hours=12)]
    m = m.sort_values("saved").drop_duplicates(["season", "HomeTeam", "AwayTeam"], keep="last")
    if m.empty:
        print("None of your predicted matches has a result yet. Run update.py after they're played.")
        return

    past = matches[matches.season.between(models.TRAIN_FROM, models.TEST_SEASON - 1)]
    base = models.Constant().fit(past).predict(m)
    mine = m[["P_both", "P_one", "P_neither"]].set_axis(models.CLASSES, axis=1)
    actual = m.outcome.to_numpy()
    print(f"Matches scored: {len(m)}")
    print(f"Both teams scored: {np.mean(actual == 'both'):.1%} "
          f"(average prediction {m.P_both.mean():.1%})")
    print(f"Log loss: {models.scores(mine, actual)['log_loss']:.4f} "
          f"(same-rates baseline {models.scores(base, actual)['log_loss']:.4f}), lower is better")
    if len(m) < 100:
        print("Too few matches to judge the model yet.")


if __name__ == "__main__":
    main()