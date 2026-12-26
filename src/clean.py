"""Phase 3: clean each raw season file on its own.

Run from the project root:  python src/clean.py
Each data/raw/X.csv becomes data/processed/X_clean.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"

CURRENT_SEASON = 2026  # 26/27, still in progress
DIVISIONS = {"E0": (20, 380), "E1": (24, 552)}  # code: (teams, matches)

TEXT_COLS = ["Div", "Date", "HomeTeam", "AwayTeam"]
STAT_COLS = ["FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST",
             "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]

# Other spellings -> football-data.co.uk spelling.
# predict.py should reuse this for your fixtures file.
TEAM_ALIASES = {
    "Manchester United": "Man United",
    "Manchester Utd": "Man United",
    "Manchester City": "Man City",
    "Newcastle United": "Newcastle",
    "Tottenham Hotspur": "Tottenham",
    "Spurs": "Tottenham",
    "Nottingham Forest": "Nott'm Forest",
    "Wolverhampton Wanderers": "Wolves",
    "West Ham United": "West Ham",
    "Brighton & Hove Albion": "Brighton",
    "Leeds United": "Leeds",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    "Luton Town": "Luton",
    "Norwich City": "Norwich",
    "AFC Bournemouth": "Bournemouth",
    "Sheffield Utd": "Sheffield United",
    "Coventry City": "Coventry",
    "Hull City": "Hull",
}


def standardise_team(name: str) -> str:
    name = " ".join(str(name).split())
    return TEAM_ALIASES.get(name, name)


def load_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="replace")
    missing = set(TEXT_COLS + STAT_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    df = df[TEXT_COLS + STAT_COLS].dropna(how="all", subset=TEXT_COLS).copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    return df


def clean_season(path: Path) -> pd.DataFrame:
    df = load_file(path)
    for col in ["HomeTeam", "AwayTeam"]:
        df[col] = df[col].map(standardise_team, na_action="ignore")

    if df[TEXT_COLS + ["FTHG", "FTAG"]].isna().any().any():
        raise ValueError("missing dates, teams or full-time goals")
    if df["Div"].nunique() != 1 or df["Div"].iloc[0] not in DIVISIONS:
        raise ValueError(f"unexpected division: {df['Div'].unique()}")
    if df.duplicated(["HomeTeam", "AwayTeam"]).any():
        raise ValueError("duplicate fixtures")

    # A season is labelled by its starting year: 2021 means 21/22
    seasons = (df["Date"].dt.year - (df["Date"].dt.month < 7)).unique()
    if len(seasons) != 1:
        raise ValueError(f"more than one season in the file: {seasons}")
    df["season"] = seasons[0]

    n_teams, n_matches = DIVISIONS[df["Div"].iloc[0]]
    teams = set(df["HomeTeam"]) | set(df["AwayTeam"])
    if seasons[0] != CURRENT_SEASON and (len(teams), len(df)) != (n_teams, n_matches):
        raise ValueError(f"{len(teams)} teams and {len(df)} matches, "
                         f"expected {n_teams} and {n_matches}")

    df = df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    df["match_id"] = (df["Div"] + "_" + df["season"].astype(str) + "_"
                      + (df.index + 1).astype(str))
    df["outcome"] = np.select(
        [(df.FTHG > 0) & (df.FTAG > 0), (df.FTHG == 0) & (df.FTAG == 0)],
        ["both", "neither"], default="one")
    return df


def main() -> None:
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {RAW_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in files:
        try:
            df = clean_season(path)
        except ValueError as e:
            print(f"FAILED {path.name}: {e}")
            continue
        df.to_csv(OUT_DIR / f"{path.stem}_clean.csv", index=False)
        print(f"OK {path.name}: {len(df)} matches, "
              f"{df['outcome'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()