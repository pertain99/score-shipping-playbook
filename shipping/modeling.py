"""The candidate models: a points-based scorecard, gradient boosting, and helpers to calibrate and scale."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from cashflow.features import BASELINE, CASHFLOW

FEATURES = CASHFLOW + BASELINE

# +1: risk can only rise with the input, -1: risk can only fall, 0: unconstrained.
# These encode what we are willing to defend to a member, a lender and a regulator.
MONOTONE = {
    "est_monthly_income": -1, "income_confidence": -1, "avg_balance_14d": -1, "min_balance_14d": -1,
    "avg_balance_90d": -1, "balance_at_pull": -1, "cushion_after_loan": -1, "deposits_90d": -1,
    "days_negative_30d": 1, "overdraft_fees_30d": 1, "overdraft_fees_90d": 1, "nsf_returned_30d": 1,
    "advance_apps_60d": 1, "advance_txns_30d": 1, "amount_to_income": 1, "obligations_to_income": 1,
    "income_stopped": 1, "rent_overdue": 1, "weekly_income_cv": 1, "amount": 1,
}

GBM_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0)


def fit_gbm(X, y, train, valid, cols=FEATURES, monotone=False, sample_weight=None, **over):
    params = {**GBM_PARAMS, **over}
    if monotone:
        params["monotone_constraints"] = [MONOTONE.get(c, 0) for c in cols]
    m = lgb.LGBMClassifier(**params)
    w = None if sample_weight is None else sample_weight[train]
    m.fit(X.loc[train, cols], y[train], sample_weight=w, eval_set=[(X.loc[valid, cols], y[valid])],
          eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


# ----------------------------------------------------------------------------- scorecard
class Scorecard:
    """Weight-of-evidence logistic regression, the classic credit scorecard.

    Each input is cut into a few bins, each bin gets a weight of evidence
    WoE = ln(share of goods in the bin / share of bads in the bin),
    and a logistic regression is fitted on the WoE values. The result is a table of
    points per bin that a person can read and add up by hand.
    """

    def __init__(self, cols, bins: int = 5, pdo: float = 20.0, base_score: float = 70.0, base_odds: float = 10.0):
        self.cols, self.bins = list(cols), bins
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)   # base_score when good:bad odds = base_odds

    def _bin(self, col, x):
        return np.where(np.isnan(x), -1, np.searchsorted(self.edges_[col], x, side="right"))

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.edges_, self.woe_, self.iv_ = {}, {}, {}
        good, bad = (y == 0).sum(), (y == 1).sum()
        for c in self.cols:
            x = X[c].to_numpy(float)
            self.edges_[c] = np.unique(np.nanquantile(x, np.linspace(0, 1, self.bins + 1))[1:-1])
            b = self._bin(c, x)
            woe, iv = {}, 0.0
            for k in np.unique(b):
                g = ((y == 0) & (b == k)).sum() + 0.5
                bd = ((y == 1) & (b == k)).sum() + 0.5
                woe[k] = np.log((g / good) / (bd / bad))
                iv += (g / good - bd / bad) * woe[k]
            self.woe_[c], self.iv_[c] = woe, iv
        self.lr_ = LogisticRegression(C=0.5, max_iter=2000).fit(self._woe(X), y)
        return self

    def _woe(self, X):
        out = np.zeros((len(X), len(self.cols)))
        for j, c in enumerate(self.cols):
            b = self._bin(c, X[c].to_numpy(float))
            out[:, j] = pd.Series(b).map(self.woe_[c]).fillna(0.0).to_numpy()
        return out

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._woe(X))[:, 1]

    def points_table(self) -> pd.DataFrame:
        rows = []
        for j, c in enumerate(self.cols):
            lo = np.concatenate([[-np.inf], self.edges_[c]])
            hi = np.concatenate([self.edges_[c], [np.inf]])
            for k, w in sorted(self.woe_[c].items()):
                rng = "missing" if k == -1 else f"[{lo[k]:.4g}, {hi[k]:.4g})"
                rows.append({"input": c, "bin": rng, "woe": w, "points": -self.factor * self.lr_.coef_[0, j] * w})
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- calibration and scaling
def calibrate(p_valid, y_valid):
    """Isotonic regression fitted on the validation period. Returns a function p -> calibrated p."""
    iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(p_valid, y_valid)
    return iso.predict


class PlattCalibrator:
    """Smooth calibration: a logistic regression on the model's log-odds.

    Used for the shipped score instead of isotonic regression. Isotonic output is a step function,
    so the 1-99 score takes only a few distinct values and a tiny change in the model moves whole
    blocks of members across a band edge. The before-and-after gate caught exactly that.
    """

    def __init__(self, p_valid, y_valid):
        self.lr = LogisticRegression(C=100.0).fit(self._z(p_valid), y_valid)

    @staticmethod
    def _z(p):
        p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def __call__(self, p):
        return self.lr.predict_proba(self._z(p))[:, 1]


def to_score(p, lo: int = 1, hi: int = 99):
    """Map probability of bad to the 1-99 scale lenders see: higher is safer."""
    return np.clip(np.round(100 * (1 - np.asarray(p))), lo, hi).astype(int)


# ----------------------------------------------------------------------------- the shipped object
class ScoreModel:
    """What gets shipped: the booster, its calibrator, and the list of inputs it expects.

    Defined in an importable module on purpose. A class defined in a script that is run with
    `python -m` is pickled as `__main__.ScoreModel` and cannot be loaded by any other program.
    """

    def __init__(self, booster, calibrator, features, meta):
        self.booster, self.calibrator, self.features, self.meta = booster, calibrator, list(features), meta

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ValueError(f"missing inputs: {missing}")
        return self.calibrator(self.booster.predict_proba(X[self.features])[:, 1])

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return to_score(self.predict_proba(X))
