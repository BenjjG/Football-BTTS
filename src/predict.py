"""Phase 9: probabilities for a list of upcoming fixtures.

Run from the project root:  python src/predict.py fixtures.csv
The CSV needs the columns Date, HomeTeam, AwayTeam (dates as 02/01/2027 or 2027-01-02).
"""
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

import features
import models  # noqa: F401  (needed to load the saved model)
from clean import standardise_team

ROOT = Path(__file__).resolve().parents[1]


def parse_date(text: str) -> pd.Timestamp:
    text = str(text).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return pd.Timestamp(datetime.strptime(text, fmt))
        except ValueError:
            pass
    raise ValueError(f"Cannot read date '{text}'. Use 02/01/2027 or 2027-01-02.")


def read_fixtures(path: str, history: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", skipinitialspace=True)
    missing = {"Date", "HomeTeam", "AwayTeam"} - set(df.columns)
    if missing:
        raise ValueError(f"Fixtures file is missing columns: {sorted(missing)}")
    df = df[["Date", "HomeTeam", "AwayTeam"]].dropna(how="all")
    if df.empty or df.isna().any().any():
        raise ValueError("Fixtures file is empty or has blank cells")
    df["Date"] = df.Date.map(parse_date)

    last = history.Date.max()
    errors = []
    for col in ["HomeTeam", "AwayTeam"]:
        df[col] = df[col].map(standardise_team)
    for r in df.itertuples():
        season = r.Date.year - (r.Date.month < 7)
        known = history[history.season == season]
        if known.empty:  # new season with no results yet
            known = history
        teams = set(known.HomeTeam) | set(known.AwayTeam)
        for team in (r.HomeTeam, r.AwayTeam):
            if team not in teams:
                errors.append(f"Unknown team '{team}'. Valid names: {sorted(teams)}")
        if r.HomeTeam == r.AwayTeam:
            errors.append(f"{r.HomeTeam} cannot play itself")
        if r.Date <= last:
            errors.append(f"{r.Date:%d/%m/%Y} is not after the latest result ({last:%d/%m/%Y})")
    if errors:
        raise ValueError("\n".join(dict.fromkeys(errors)))

    if (df.Date.max() - last).days > 14:
        print(f"Warning: latest result is {last:%d/%m/%Y}. Update your data for better estimates.")
    if pd.concat([df.HomeTeam, df.AwayTeam]).duplicated().any():
        print("Warning: a team appears twice; its later game ignores the earlier result.")
    return df.sort_values("Date", kind="stable").reset_index(drop=True)


def run(history: pd.DataFrame, fixtures: pd.DataFrame):
    """Predict, log to outputs/ and return (table, average BTTS rate, file path)."""
    model = joblib.load(ROOT / "models" / "model.joblib")
    p = model.predict(features.features_for(history, fixtures))

    out = fixtures.assign(P_both=p.both, P_one=p.one, P_neither=p.neither,
                          P_btts_no=p.one + p.neither)
    seasons = history[history.season.between(models.TRAIN_FROM, models.TEST_SEASON - 1)]
    average = seasons.outcome.eq("both").mean()
    out["P_both_vs_average"] = out.P_both - average

    (ROOT / "outputs").mkdir(exist_ok=True)
    path = ROOT / "outputs" / f"predictions_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.3f")
    return out, average, path


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/predict.py fixtures.csv")
    history = features.load_matches()
    try:
        fixtures = read_fixtures(sys.argv[1], history)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))

    out, average, path = run(history, fixtures)

    shown = out.copy()
    shown["Date"] = shown.Date.dt.strftime("%d/%m/%Y")
    for c in ["P_both", "P_one", "P_neither", "P_btts_no"]:
        shown[c] = shown[c].map("{:.1%}".format)
    shown["P_both_vs_average"] = (out.P_both_vs_average * 100).map("{:+.1f} pts".format)
    print(shown.to_string(index=False))
    print(f"\nAverage rate of both teams scoring: {average:.1%}\nSaved to {path}")


if __name__ == "__main__":
    main()