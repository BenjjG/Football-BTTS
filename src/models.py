"""Phase 7 (with the Phase 5 baselines): fit, compare and save models.

Run from the project root:  python src/models.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["both", "one", "neither"]
TRAIN_FROM = 2022          # 21/22 has no ratings
VALIDATE = [2023, 2024, 2025]
TEST_SEASON = 2026         # never used here

CLF_COLS = ["home_expected", "away_expected", "home_sot_matchup", "away_sot_matchup",
            "home_scored_10", "away_scored_10", "home_clean_sheet_10",
            "away_clean_sheet_10", "home_promoted", "away_promoted", "league_avg"]


def as_frame(both, one, neither):
    p = np.clip(np.column_stack([both, one, neither]), 1e-6, 1)
    return pd.DataFrame(p / p.sum(axis=1, keepdims=True), columns=CLASSES)


class Constant:
    def fit(self, train):
        self.p = train.outcome.value_counts(normalize=True).reindex(CLASSES).fillna(0)
        return self

    def predict(self, X):
        return as_frame(*[np.full(len(X), self.p[c]) for c in CLASSES])


class TeamRate:
    def fit(self, train):
        return self

    def predict(self, X):
        h = (X.home_scored_10.fillna(.75) + 1 - X.away_clean_sheet_10.fillna(.25)) / 2
        a = (X.away_scored_10.fillna(.75) + 1 - X.home_clean_sheet_10.fillna(.25)) / 2
        h, a = h.clip(.05, .95), a.clip(.05, .95)
        return as_frame(h * a, h * (1 - a) + a * (1 - h), (1 - h) * (1 - a))


def goal_rows(X):
    """Two rows per match: one for each side's goals."""
    rows = []
    for me, opp, home in [("home", "away", 1), ("away", "home", 0)]:
        rows.append(pd.DataFrame({
            "attack": np.log(X[f"{me}_attack"].clip(.2)),
            "opp_defence": np.log(X[f"{opp}_defence"].clip(.2)),
            "gf": X[f"{me}_gf_ewm"], "opp_ga": X[f"{opp}_ga_ewm"],
            "sot": X[f"{me}_sot_for_ewm"], "opp_sot": X[f"{opp}_sot_against_ewm"],
            "promoted": X[f"{me}_promoted"], "opp_promoted": X[f"{opp}_promoted"],
            "league": X.league_avg, "home": home}))
    return pd.concat(rows, ignore_index=True)


class Goals:
    """Model A: Poisson goals, optionally with the Dixon-Coles low-score correction."""

    def __init__(self, alpha=0.1, dixon_coles=False):
        self.alpha, self.dixon_coles = alpha, dixon_coles

    def fit(self, train):
        y = np.concatenate([train.FTHG, train.FTAG])
        self.model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   PoissonRegressor(alpha=self.alpha, max_iter=1000))
        self.model.fit(goal_rows(train), y)
        self.rho = 0.0
        if self.dixon_coles:
            lh, la = self.rates(train)
            h, a = train.FTHG.to_numpy(), train.FTAG.to_numpy()

            def loss(r):
                tau = np.ones(len(h))
                for (i, j), v in {(0, 0): 1 - lh * la * r, (0, 1): 1 + lh * r,
                                  (1, 0): 1 + la * r, (1, 1): np.full(len(h), 1 - r)}.items():
                    mask = (h == i) & (a == j)
                    tau[mask] = v[mask]
                return -np.log(np.clip(tau, 1e-9, None)).sum()

            self.rho = minimize_scalar(loss, bounds=(-.15, .15), method="bounded").x
        return self

    def rates(self, X):
        lam = self.model.predict(goal_rows(X))
        return lam[:len(X)], lam[len(X):]

    def predict(self, X):
        lh, la = self.rates(X)
        p00 = np.exp(-lh - la)
        both = (1 - np.exp(-lh)) * (1 - np.exp(-la)) - self.rho * lh * la * p00
        neither = p00 * (1 - self.rho * lh * la)
        return as_frame(both, 1 - both - neither, neither)


class Classifier:
    """Model B: predicts the three outcomes directly."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, train):
        self.model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   self.estimator)
        self.model.fit(train[CLF_COLS], train.outcome)
        return self

    def predict(self, X):
        p = pd.DataFrame(self.model.predict_proba(X[CLF_COLS]), columns=self.model.classes_)
        return as_frame(*[p[c] for c in CLASSES])


class Blend:
    """Model C: average of A and B."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def fit(self, train):
        self.a.fit(train)
        self.b.fit(train)
        return self

    def predict(self, X):
        return (self.a.predict(X) + self.b.predict(X)) / 2


def logistic(C):
    return Classifier(LogisticRegression(C=C, max_iter=5000))


def candidates():
    out = {"constant rates": Constant(), "team rates": TeamRate()}
    for alpha in [0.03, 0.1, 0.3, 1.0]:
        out[f"A poisson alpha={alpha}"] = Goals(alpha)
        out[f"A dixon-coles alpha={alpha}"] = Goals(alpha, True)
    for C in [0.003, 0.01, 0.03, 0.1]:
        out[f"B logistic C={C}"] = logistic(C)
    out["B boosting"] = Classifier(HistGradientBoostingClassifier(
        max_depth=2, learning_rate=0.02, max_iter=100, min_samples_leaf=60, random_state=0))
    return out


def scores(p, outcome):
    y = np.column_stack([outcome == c for c in CLASSES]).astype(float)
    p = p.to_numpy()
    b = np.clip(p[:, 0], 1e-6, 1 - 1e-6)
    return {"log_loss": -np.mean(np.log((p * y).sum(axis=1))),
            "brier": np.mean(((p - y) ** 2).sum(axis=1)),
            "btts_log_loss": -np.mean(y[:, 0] * np.log(b) + (1 - y[:, 0]) * np.log(1 - b))}


def walk_forward(data, model):
    """Train on earlier seasons only, predict the next one."""
    preds, rows = [], []
    for season in VALIDATE:
        train = data[(data.season >= TRAIN_FROM) & (data.season < season)]
        test = data[data.season == season]
        p = model.fit(train).predict(test)
        preds.append(p.assign(season=season, outcome=test.outcome.to_numpy()))
        rows.append(scores(p, test.outcome.to_numpy()))
    return pd.concat(preds, ignore_index=True), rows


def calibrate(preds):
    """Platt scaling learned on earlier seasons' predictions only."""
    print("\nCalibration check (scored on 24/25 and 25/26)")
    before, after = [], []
    for season in VALIDATE[1:]:
        past, now = preds[preds.season < season], preds[preds.season == season]
        cal = LogisticRegression(C=1.0, max_iter=5000)
        cal.fit(np.log(past[CLASSES]), past.outcome)
        p = pd.DataFrame(cal.predict_proba(np.log(now[CLASSES])), columns=cal.classes_)[CLASSES]
        before.append(scores(now[CLASSES], now.outcome.to_numpy())["log_loss"])
        after.append(scores(p, now.outcome.to_numpy())["log_loss"])
    print(f"  log loss without: {np.mean(before):.4f}   with: {np.mean(after):.4f}")


def main():
    data = pd.read_csv(ROOT / "data" / "processed" / "features.csv", parse_dates=["Date"])
    data = data[data.season < TEST_SEASON].reset_index(drop=True)
    models = candidates()
    results = {name: walk_forward(data, m) for name, m in models.items()}

    def mean_loss(name):
        return np.mean([r["log_loss"] for r in results[name][1]])

    best_a = min((n for n in models if n.startswith("A ")), key=mean_loss)
    best_b = min((n for n in models if n.startswith("B ")), key=mean_loss)
    models["C blend"] = Blend(models[best_a], models[best_b])
    results["C blend"] = walk_forward(data, models["C blend"])

    table = pd.DataFrame({n: pd.DataFrame(r[1]).mean() for n, r in results.items()}).T
    for season, i in zip(VALIDATE, range(3)):
        table[f"ll_{season}"] = [results[n][1][i]["log_loss"] for n in table.index]
    print(table.sort_values("log_loss").round(4).to_string())

    best = min(results, key=mean_loss)
    preds = results[best][0]
    print(f"\nBest A: {best_a}\nBest B: {best_b}\nLowest log loss: {best}")
    calibrate(preds)
    print("\nP(both) by fifth of predictions (predicted vs actual)")
    fifth = pd.qcut(preds.both.rank(method="first"), 5, labels=False)
    print(preds.assign(actual=preds.outcome.eq("both"), fifth=fifth)
          .groupby("fifth")[["both", "actual"]].mean().round(3).to_string())

    if best in ("constant rates", "team rates"):
        print("\nNo model beat the baselines; saving the best goals model instead.")
        best = best_a
    final = models[best].fit(data[data.season >= TRAIN_FROM])
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models" / "model.joblib")
    print(f"Saved {best} to models/model.joblib")


if __name__ == "__main__":
    import models  # so the saved model can be loaded from other scripts
    models.main()