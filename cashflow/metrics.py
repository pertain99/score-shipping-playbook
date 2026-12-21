"""Evaluation metrics for credit scores.

Convention: `y` is 1 for a bad loan, `p` is a predicted probability of bad (higher = riskier).
For a score where higher = safer, pass `-score`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# ----------------------------------------------------------------------------- rank ordering
def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def gini(y, p) -> float:
    return 2 * auc(y, p) - 1


def ks(y, p) -> float:
    """Largest gap between the cumulative share of bads and of goods, sorted by risk."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p), kind="stable")
    yb = y[order]
    cum_bad = np.cumsum(yb) / max(yb.sum(), 1)
    cum_good = np.cumsum(1 - yb) / max((1 - yb).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))


def bad_rate_at_approval(y, p, approve_share: float) -> float:
    """Bad rate among the safest `approve_share` of loans."""
    y, p = np.asarray(y), np.asarray(p)
    k = max(int(round(approve_share * len(p))), 1)
    return float(y[np.argsort(p, kind="stable")[:k]].mean())


def band_table(y, score, edges, amount=None) -> pd.DataFrame:
    """Bad rate by score band, by count and (optionally) by dollars."""
    df = pd.DataFrame({"y": np.asarray(y, float), "band": pd.cut(score, edges, right=False)})
    df["amt"] = 1.0 if amount is None else np.asarray(amount, float)
    g = df.groupby("band", observed=True)
    t = g.agg(loans=("y", "size"), bads=("y", "sum"), dollars=("amt", "sum")).reset_index()
    t["bad_rate"] = t["bads"] / t["loans"]
    t["bad_rate_dollars"] = g.apply(lambda d: (d["y"] * d["amt"]).sum() / d["amt"].sum(), include_groups=False).to_numpy()
    se = np.sqrt(t["bad_rate"] * (1 - t["bad_rate"]) / t["loans"])
    t["ci_low"], t["ci_high"] = (t["bad_rate"] - 1.96 * se).clip(0), (t["bad_rate"] + 1.96 * se).clip(upper=1)
    t["out_of_order"] = t["bad_rate"].diff() > 0          # safer band with a HIGHER bad rate than the one below
    return t


# ----------------------------------------------------------------------------- calibration
def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    df["bin"] = pd.qcut(df["p"], bins, duplicates="drop")
    return df.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index()


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error: average |predicted - observed| weighted by bin size."""
    t = calibration_table(y, p, bins)
    return float((t["n"] * (t["predicted"] - t["observed"]).abs()).sum() / t["n"].sum())


# ----------------------------------------------------------------------------- stability
def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of `actual` against the `expected` (reference) sample."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    e_nan, a_nan = np.isnan(e).mean(), np.isnan(a).mean()
    edges = np.unique(np.nanquantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                    # near-constant feature: compare share at the mode
        edges = np.array([-np.inf, np.nanmedian(e) + 1e-9, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.append(np.histogram(e[~np.isnan(e)], edges)[0] / len(e), e_nan)
    pa = np.append(np.histogram(a[~np.isnan(a)], edges)[0] / len(a), a_nan)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


# ----------------------------------------------------------------------------- uncertainty
def bootstrap_ci(metric, y, p, n_boot: int = 500, seed: int = 0, alpha: float = 0.05):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(metric(y[i], p[i]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(metric, y, p_new, p_old, n_boot: int = 500, seed: int = 0, alpha: float = 0.05):
    """Point estimate and CI for metric(new) - metric(old), resampling the same loans for both."""
    y, p_new, p_old = np.asarray(y), np.asarray(p_new), np.asarray(p_old)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(metric(y[i], p_new[i]) - metric(y[i], p_old[i]))
    d = np.array(d)
    return {"diff": float(metric(y, p_new) - metric(y, p_old)), "low": float(np.quantile(d, alpha / 2)),
            "high": float(np.quantile(d, 1 - alpha / 2)), "share_positive": float((d > 0).mean())}


# ----------------------------------------------------------------------------- fairness
def adverse_impact_ratio(approved, group, protected="B", reference="A") -> float:
    """Approval rate of the protected group divided by that of the reference group."""
    approved, group = np.asarray(approved, bool), np.asarray(group)
    return float(approved[group == protected].mean() / approved[group == reference].mean())


def standardized_mean_difference(x, group, protected="B", reference="A") -> float:
    x, group = np.asarray(x, float), np.asarray(group)
    a, b = x[group == reference], x[group == protected]
    return float((np.nanmean(b) - np.nanmean(a)) / np.nanstd(x))


# ----------------------------------------------------------------------------- old score vs new score
def swap_set(y, p_old, p_new, approve_share: float) -> pd.DataFrame:
    """Who moves when the new score replaces the old one at the same approval rate."""
    y, p_old, p_new = np.asarray(y, float), np.asarray(p_old), np.asarray(p_new)
    k = int(round(approve_share * len(y)))
    a_old = np.zeros(len(y), bool)
    a_new = np.zeros(len(y), bool)
    a_old[np.argsort(p_old, kind="stable")[:k]] = True
    a_new[np.argsort(p_new, kind="stable")[:k]] = True
    seg = np.select([a_old & a_new, ~a_old & a_new, a_old & ~a_new], ["approved by both", "swap in", "swap out"],
                    "declined by both")
    t = pd.DataFrame({"segment": seg, "y": y}).groupby("segment").agg(loans=("y", "size"), bad_rate=("y", "mean"))
    return t.reindex(["approved by both", "swap in", "swap out", "declined by both"]).reset_index()
