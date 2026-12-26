"""Phase 6: one row of pre-match features per fixture.

Run from the project root:  python src/features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

PROMOTED_2021 = {"Brentford", "Norwich", "Watford"}  # no 20/21 file to infer these
K = 10  # weight of last season's rating, measured in matches


def load_matches() -> pd.DataFrame:
    files = sorted(PROCESSED.glob("*_clean.csv"))
    df = pd.concat([pd.read_csv(f, parse_dates=["Date"]) for f in files])
    df = df[df.Div == "E0"]  # Premier League only
    return df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)


def league_average(df: pd.DataFrame) -> pd.Series:
    """Goals per team per match over about the last 380 matches, earlier dates only."""
    day = df.assign(g=df.FTHG + df.FTAG, n=df.FTHG.notna()).groupby("Date")[["g", "n"]].sum()
    # 114 matchdays is roughly one season
    past = day.shift(1).rolling(114, min_periods=1).sum()
    return df.Date.map(past.g / (2 * past.n))


def team_table(df: pd.DataFrame) -> pd.DataFrame:
    sides = []
    for venue, team, gf, ga, sf, sa in [
            ("H", "HomeTeam", "FTHG", "FTAG", "HST", "AST"),
            ("A", "AwayTeam", "FTAG", "FTHG", "AST", "HST")]:
        sides.append(pd.DataFrame({
            "row": df.index, "Date": df.Date, "season": df.season, "venue": venue,
            "team": df[team], "gf": df[gf], "ga": df[ga], "sot_for": df[sf],
            "sot_against": df[sa], "lg": df.lg}))
    t = pd.concat(sides).sort_values(["Date", "row"]).reset_index(drop=True)
    # keep unplayed matches as missing, not as "did not score"
    t["scored"] = t.gf.gt(0).astype(float).where(t.gf.notna())
    t["clean_sheet"] = t.ga.eq(0).astype(float).where(t.ga.notna())
    return t


def add_form(t: pd.DataFrame) -> list:
    teams_in = t.groupby("season").team.agg(set).to_dict()
    t["promoted"] = [
        int(team in PROMOTED_2021) if s == 2021 else int(team not in teams_in.get(s - 1, set()))
        for team, s in zip(t.team, t.season)]
    # a "spell" is an unbroken run in the league: old form is dropped after relegation
    first = ~t.duplicated(["team", "season"])
    t["spell"] = (first & t.promoted.eq(1)).astype(int).groupby(t.team).cumsum()

    new = {}
    overall = t.groupby(["team", "spell"])
    venue = t.groupby(["team", "spell", "venue"])
    for col in ["gf", "ga", "sot_for", "sot_against", "scored", "clean_sheet"]:
        for n in (5, 10):
            new[f"{col}_{n}"] = overall[col].transform(
                lambda s: s.shift(1).rolling(n, min_periods=3).mean())
        new[f"{col}_ewm"] = overall[col].transform(
            lambda s: s.shift(1).ewm(halflife=5, min_periods=3).mean())
        new[f"{col}_venue"] = venue[col].transform(
            lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    for name, values in new.items():
        t[name] = values
    return list(new)


def add_ratings(t: pd.DataFrame) -> list:
    """Attack and defence relative to the league (1.0 = average), carried between seasons."""
    for col, name in [("gf", "attack"), ("ga", "defence")]:
        rel = t[col] / t.lg
        season_avg = rel.groupby([t.season, t.team]).mean()
        promoted = t.groupby(["season", "team"]).promoted.first()
        prior = {}
        for (s, team) in season_avg.index:
            if promoted[(s, team)]:
                # how earlier promoted sides did; never uses the current season
                old = season_avg[promoted.eq(1) & (season_avg.index.get_level_values(0) < s)]
                prior[(s, team)] = old.mean()
            else:
                prior[(s, team)] = season_avg.get((s - 1, team), np.nan)
        p = pd.Series([prior[k] for k in zip(t.season, t.team)], index=t.index)
        keys = [t.season, t.team]
        total = rel.fillna(0).groupby(keys).cumsum() - rel.fillna(0)
        n = rel.notna().astype(int).groupby(keys).cumsum() - rel.notna().astype(int)
        t[name] = (total + K * p) / (n + K)
    return ["attack", "defence"]


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    df = matches.reset_index(drop=True).copy()
    df["lg"] = league_average(df)
    t = team_table(df)
    cols = add_form(t) + add_ratings(t) + ["promoted"]

    keep = [c for c in ["match_id", "season", "Date", "HomeTeam", "AwayTeam",
                        "FTHG", "FTAG", "outcome"] if c in df]
    out = df[keep].copy()
    out["league_avg"] = df.lg
    for venue, side in [("H", "home"), ("A", "away")]:
        part = t[t.venue == venue].set_index("row")[cols].add_prefix(f"{side}_")
        out = out.join(part)

    # home attack against away defence, and the reverse
    out["home_expected"] = out.home_attack * out.away_defence * out.league_avg
    out["away_expected"] = out.away_attack * out.home_defence * out.league_avg
    out["home_sot_matchup"] = (out.home_sot_for_ewm + out.away_sot_against_ewm) / 2
    out["away_sot_matchup"] = (out.away_sot_for_ewm + out.home_sot_against_ewm) / 2
    return out


def features_for(history: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """For predict.py: fixtures has Date, HomeTeam, AwayTeam."""
    results = []
    for date, day in fixtures.groupby("Date"):
        day = day.assign(season=date.year - (date.month < 7))
        combined = pd.concat([history[history.Date < date], day], ignore_index=True)
        results.append(build_features(combined).tail(len(day)))
    return pd.concat(results, ignore_index=True)


def check_leakage(matches: pd.DataFrame, full: pd.DataFrame) -> None:
    """Hide a day's results and all later matches; that day's features must not change."""
    dates = matches.Date.drop_duplicates()
    for date in dates.iloc[5::25]:
        past = matches[matches.Date <= date].copy()
        past.loc[past.Date == date, ["FTHG", "FTAG", "HST", "AST"]] = np.nan
        rebuilt = build_features(past)
        mask = rebuilt.Date == date
        cols = [c for c in rebuilt.columns[rebuilt.columns.get_loc("league_avg"):]]
        a = rebuilt.loc[mask, cols].to_numpy(float)
        b = full.loc[full.Date == date, cols].to_numpy(float)
        if not np.allclose(a, b, equal_nan=True):
            raise AssertionError(f"Leakage on {date.date()}")
    print(f"Leakage check passed on {len(dates.iloc[5::25])} match days")


def main() -> None:
    matches = load_matches()
    feats = build_features(matches)
    check_leakage(matches, feats)
    feats.to_csv(PROCESSED / "features.csv", index=False)
    print(f"Saved {len(feats)} rows, {feats.shape[1]} columns")
    print(feats.groupby("season").apply(lambda g: g.isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()