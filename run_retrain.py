"""Models that update as new data arrives: how much does it help, and how fast can it react?

At the start of each month from June to November 2026, four options are scored on that month's
requests, using only outcomes that were KNOWN at the start of the month (a loan's label is not
known until 30 days after its due date):

    static              trained once on loans requested before April
    recalibrated        the static model, with its probabilities re-fitted on the latest matured loans
    recalibrated early  the same, but re-levelled on an early signal (late 3 days after due) that
                        is known about four weeks sooner than the 30-day outcome
    retrained           refitted from scratch on every matured loan

Run:  python run_retrain.py      (about 1 minute)
Writes reports/retrain.json and docs/img/retrain.png.
"""
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cashflow import metrics as M  # noqa: E402
from cashflow.labels import build_labels  # noqa: E402
from shipping import modeling as md  # noqa: E402
from shipping.data import load  # noqa: E402

warnings.filterwarnings("ignore")
P = load()
X, req, when = P.X, P.requests, P.requests["requested_at"]
y_final = P.y
static = md.fit_gbm(X, y_final, P.train, P.valid, monotone=True)
raw_static = static.predict_proba(X[md.FEATURES])[:, 1]
cal0 = md.calibrate(raw_static[P.valid], y_final[P.valid])
z = logit(np.clip(raw_static, 1e-5, 1 - 1e-5))
clip = lambda p: np.clip(p, 1e-5, 1 - 1e-5)

rows = []
for month in pd.period_range("2026-06", "2026-11", freq="M"):
    start = month.start_time
    score_m = ((when >= start) & (when < (month + 1).start_time)).to_numpy() & ~np.isnan(y_final)
    if score_m.sum() < 200:
        continue
    y_known = build_labels(req, start)["bad"].to_numpy()                # what we knew on the first of the month
    known = ~np.isnan(y_known)
    recent = known & (when >= start - pd.Timedelta(days=120)).to_numpy()
    out = {"month": str(month), "loans": int(score_m.sum()), "observed": float(y_final[score_m].mean()),
           "newest_labelled_request": str(when[known].max().date()), "labels_known": int(known.sum())}
    preds = {"static": cal0(raw_static)}
    # recalibrate: refit intercept and slope on the most recent matured loans
    lr = LogisticRegression(C=100).fit(z[recent].reshape(-1, 1), y_known[recent])
    preds["recalibrated"] = lr.predict_proba(z.reshape(-1, 1))[:, 1]
    # early signal: late 3 days after due. Re-level by how much the late rate moved against the training period.
    due_known = req["funded"] & (req["due_date"] + pd.Timedelta(days=3) <= start)
    late = ~(req["repaid_at"].notna() & (req["repaid_at"] <= req["due_date"] + pd.Timedelta(days=3)))
    ref = due_known & (when < "2026-04-01")
    cur = due_known & (req["due_date"] >= start - pd.Timedelta(days=28))
    ratio = (late[cur].mean() / (1 - late[cur].mean())) / (late[ref].mean() / (1 - late[ref].mean()))
    preds["recalibrated early"] = expit(logit(clip(preds["static"])) + np.log(ratio))
    out["early_signal_odds_ratio"] = float(ratio)
    # retrain on everything matured, validating on the newest 20% by date
    idx = np.flatnonzero(known)
    cut = when.iloc[idx].quantile(0.8)
    tr_m = known & (when < cut).to_numpy()
    va_m = known & (when >= cut).to_numpy()
    m = md.fit_gbm(X, y_known, tr_m, va_m, monotone=True)
    raw = m.predict_proba(X[md.FEATURES])[:, 1]
    preds["retrained"] = md.calibrate(raw[va_m], y_known[va_m])(raw)
    for k, p in preds.items():
        out[f"auc|{k}"] = M.auc(y_final[score_m], p[score_m])
        out[f"ratio|{k}"] = float(y_final[score_m].mean() / p[score_m].mean())
    rows.append(out)

T = pd.DataFrame(rows)
res = {"by_month": T.round(4).to_dict("records"),
       "mean_auc": {k: float(T[f"auc|{k}"].mean()) for k in ["static", "recalibrated", "recalibrated early", "retrained"]},
       "mean_abs_calibration_gap": {k: float((T[f"ratio|{k}"] - 1).abs().mean()) for k in ["static", "recalibrated", "recalibrated early", "retrained"]}}
Path("reports/retrain.json").write_text(json.dumps(res, indent=2, default=float))

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
col = {"static": "#9aa5b1", "recalibrated": "#2b6cb0", "recalibrated early": "#2f855a", "retrained": "#c05621"}
for k, c in col.items():
    axes[0].plot(T["month"], T[f"auc|{k}"], marker="o", color=c, label=k)
    axes[1].plot(T["month"], T[f"ratio|{k}"], marker="o", color=c, label=k)
axes[0].set_title("Rank ordering (AUC)", loc="left")
axes[1].set_title("Observed bad rate / predicted (1.0 = calibrated)", loc="left")
axes[1].axhline(1, color="#1f2933", lw=0.8, ls="--")
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.tick_params(axis="x", labelrotation=30)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.savefig("docs/img/retrain.png", dpi=130, bbox_inches="tight")
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False)); print(json.dumps({k: res[k] for k in ["mean_auc", "mean_abs_calibration_gap"]}, indent=1))
