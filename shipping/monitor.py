"""Monitoring for a score whose true outcome arrives weeks after the decision.

Three layers, fastest first:

1. Inputs and score, same day.   Did what goes INTO the model, or what comes out, change?
2. Early read, about two weeks.  Are loans coming due being repaid on time?
3. Matured outcome, six weeks+.  Does the score still rank, and is predicted risk still right?

Layer 1 catches broken data within days. Layer 3 is the truth but arrives too late to be the
only alarm. Each function returns a tidy frame so the same code can feed a dashboard or an alert.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cashflow import metrics as M
from cashflow.categorize import categorise

from . import config as cfg


def weekly(d: pd.Series) -> pd.Series:
    return d.dt.to_period("W-SUN").dt.start_time


def input_drift(X: pd.DataFrame, when: pd.Series, reference: np.ndarray, cols, start: str) -> pd.DataFrame:
    """PSI and missing-rate of each input, week by week, against the training sample."""
    wk = weekly(when)
    rows = []
    for w in sorted(wk[when >= start].unique()):
        cur = (wk == w).to_numpy()
        for c in cols:
            rows.append({"week": w, "input": c, "psi": M.psi(X.loc[reference, c], X.loc[cur, c]),
                         "mean": float(X.loc[cur, c].mean()), "missing": float(X.loc[cur, c].isna().mean()),
                         "missing_ref": float(X.loc[reference, c].isna().mean())})
    out = pd.DataFrame(rows)
    out["status"] = np.select([out["psi"] >= cfg.MONITOR["psi_alert"], out["psi"] >= cfg.MONITOR["psi_warn"]], ["alert", "warn"], "ok")
    return out


def category_coverage(transactions: pd.DataFrame, start: str) -> pd.DataFrame:
    """Share of transaction dollars the categoriser could not classify, by week of posting.

    This is the cheapest and fastest alarm for a bank or merchant changing its descriptor:
    it needs no model, no label and no waiting.
    """
    tx = transactions[(transactions["posted_at"] >= start) & (transactions["status"] == "posted")]
    _, cat = categorise(tx["description"])
    df = pd.DataFrame({"week": weekly(tx["posted_at"]), "abs": tx["amount"].abs(), "other": (cat == "other")})
    g = df.groupby("week")
    out = pd.DataFrame({"uncategorised_dollar_share": g.apply(lambda d: (d["abs"] * d["other"]).sum() / d["abs"].sum(), include_groups=False),
                        "uncategorised_row_share": g["other"].mean(), "rows": g.size()}).reset_index()
    return out


def score_drift(score: np.ndarray, when: pd.Series, reference: np.ndarray, start: str) -> pd.DataFrame:
    wk = weekly(when)
    rows = []
    for w in sorted(wk[when >= start].unique()):
        cur = (wk == w).to_numpy()
        rows.append({"week": w, "requests": int(cur.sum()), "mean_score": float(score[cur].mean()),
                     "psi": M.psi(score[reference], score[cur]),
                     "share_at_or_above_80": float((score[cur] >= 80).mean())})
    return pd.DataFrame(rows)


def early_read(requests: pd.DataFrame, as_of: str, grace_days: int = 3) -> pd.DataFrame:
    """Share of funded loans not repaid within `grace_days` of the due date, by week the loan came due.

    Known about four weeks sooner than the 30-day bad flag, and strongly related to it.
    """
    as_of = pd.Timestamp(as_of)
    f = requests[requests["funded"] & (requests["due_date"] + pd.Timedelta(days=grace_days) <= as_of)].copy()
    f["late"] = ~(f["repaid_at"].notna() & (f["repaid_at"] <= f["due_date"] + pd.Timedelta(days=grace_days)))
    f["week_due"] = weekly(f["due_date"])
    return f.groupby("week_due").agg(loans=("late", "size"), late_rate=("late", "mean")).reset_index()


def matured_performance(y: np.ndarray, p: np.ndarray, when: pd.Series, start: str, freq: str = "M") -> pd.DataFrame:
    """Rank ordering and calibration by period of request, for loans old enough to have an outcome."""
    per = when.dt.to_period(freq).astype(str).to_numpy()
    ok = ~np.isnan(y) & (when >= start).to_numpy()
    rows = []
    for k in sorted(set(per[ok])):
        m = ok & (per == k)
        if m.sum() < 200 or y[m].min() == y[m].max():
            continue
        rows.append({"period": k, "loans": int(m.sum()), "auc": M.auc(y[m], p[m]), "predicted": float(p[m].mean()),
                     "observed": float(y[m].mean()), "observed_over_predicted": float(y[m].mean() / p[m].mean())})
    out = pd.DataFrame(rows)
    out["status"] = np.where(out["observed_over_predicted"] >= cfg.MONITOR["calibration_ratio"], "alert", "ok")
    return out


def first_alert(frame: pd.DataFrame, time_col: str, condition: pd.Series):
    hit = frame.loc[condition, time_col]
    return None if hit.empty else pd.Timestamp(hit.min())
