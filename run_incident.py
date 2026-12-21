"""Replay an upstream data break and show what each monitor sees, and when.

The break: on 20 October 2026 three cash-advance apps change the text that appears on bank
statements. The categoriser no longer recognises them. Nothing errors. The inputs that count
cash-advance use decay toward zero as each member's 60-day window fills with unrecognised rows,
and the score quietly rises for exactly the members who are stacking advances.

Run:  python run_incident.py      (about 2 minutes)
Writes reports/incident.json and docs/img/incident_timeline.png.
"""
import json
import re
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cashflow import categorize, metrics as M  # noqa: E402
from cashflow.features import build_features  # noqa: E402
from cashflow.labels import build_labels  # noqa: E402
from cashflow.simulate import SimConfig, simulate  # noqa: E402
from shipping import modeling as md, monitor as mon  # noqa: E402
from shipping.data import AS_OF, load  # noqa: E402
from shipping.train import train  # noqa: E402

warnings.filterwarnings("ignore")
CHANGE, WATCH_FROM = "2026-10-20", "2026-09-07"
ADV = ["advance_apps_60d", "advance_txns_30d", "advance_repaid_30d"]

P = load()                                               # the world without the break
champion, _ = train("2026-04-01", "2026-06-01", "2026-10-01", P=P, register=False)
fallback, _ = train("2026-04-01", "2026-06-01", "2026-10-01", P=P, register=False,
                    cols=[c for c in md.FEATURES if c not in ADV + ["obligations_to_income"]])

broken = simulate(SimConfig(format_change=CHANGE))        # same seed, same people, new descriptors after CHANGE
req, when = broken["requests"], broken["requests"]["requested_at"]
assert (req["request_id"] == P.requests["request_id"]).all()
X_broken = build_features(req, broken["transactions"], broken["accounts"])
y = build_labels(req, AS_OF)["bad"].to_numpy()
# Reference for drift = every request in a recent normal period. Not the training sample: training
# loans are funded loans only, production traffic is everyone, and the two differ before anything breaks.
ref = ((when >= "2026-06-01") & (when < "2026-09-01")).to_numpy()

# the fix: two lines in the rule file
V2 = [("advance_in", r"(ADVANCEPAL|EARLYPAY|QUICKFLOAT).*CREDIT|(AP FIN SVCS|EP TECHNOLOGIES|QF LENDING).*ACH CR"),
      ("advance_out", r"(ADVANCEPAL|EARLYPAY|QUICKFLOAT).*DEBIT|(AP FIN SVCS|EP TECHNOLOGIES|QF LENDING).*ACH DR")]
old_rules = categorize._COMPILED
categorize._COMPILED = [(c, re.compile(dict(V2).get(c, rx.pattern))) for c, rx in old_rules]
X_fixed_naive = build_features(req, broken["transactions"], broken["accounts"])       # rules only
categorize.ALIASES.update({"AP": "ADVANCEPAL", "EP": "EARLYPAY", "QF": "QUICKFLOAT"})    # same lender, two names
X_fixed = build_features(req, broken["transactions"], broken["accounts"])
categorize._COMPILED = old_rules
categorize.ALIASES.clear()

s_true = md.to_score(champion.predict_proba(P.X))         # what the score should have been
s_broken = md.to_score(champion.predict_proba(X_broken))
p_broken, p_fixed, p_fallback = (champion.predict_proba(X_broken), champion.predict_proba(X_fixed),
                                 fallback.predict_proba(X_broken))

# ---------------------------------------------------------------- what each monitor saw
cov = mon.category_coverage(broken["transactions"], WATCH_FROM)
drift = mon.input_drift(X_broken, when, ref, ADV + ["est_monthly_income", "avg_balance_14d"], WATCH_FROM)
sdrift = mon.score_drift(s_broken, when, ref, WATCH_FROM)
early = mon.early_read(req, AS_OF)
early = early[early["week_due"] >= "2026-07-06"].reset_index(drop=True)
perf = mon.matured_performance(y, p_broken, when, "2026-06-01")

base_cov = cov.loc[cov["week"] < CHANGE, "uncategorised_dollar_share"].mean()
adv = drift[drift["input"] == "advance_apps_60d"]
alerts = {
    "uncategorised dollars up 3 points": mon.first_alert(cov, "week", cov["uncategorised_dollar_share"] > base_cov + 0.03),
    "advance_apps_60d PSI >= 0.10 (warn)": mon.first_alert(adv, "week", adv["psi"] >= 0.10),
    "advance_apps_60d PSI >= 0.25 (alert)": mon.first_alert(adv, "week", adv["psi"] >= 0.25),
    "score PSI >= 0.10": mon.first_alert(sdrift, "week", sdrift["psi"] >= 0.10),
}
change = pd.Timestamp(CHANGE)
res = {"change_date": CHANGE,
       "first_alert": {k: (None if v is None else {"week_starting": str(v.date()), "days_after_change": int((v - change).days)})
                       for k, v in alerts.items()},
       "weekly_uncategorised_share": cov.assign(week=cov["week"].astype(str)).round(4).to_dict("records"),
       "weekly_advance_apps": adv.assign(week=adv["week"].astype(str))[["week", "mean", "psi", "status"]].round(4).to_dict("records"),
       "weekly_score": sdrift.assign(week=sdrift["week"].astype(str)).round(4).to_dict("records")}

# ---------------------------------------------------------------- the damage
after = (when >= CHANGE).to_numpy()
users = (P.oracle["n_advance_apps"] > 0).to_numpy()
late = (when >= "2026-11-10").to_numpy()                  # windows mostly filled with new-format rows
truth = P.oracle["would_be_bad"].to_numpy().astype(float)
res["damage"] = {
    "requests_after_change": int(after.sum()),
    "advance_app_users_after_change": int((after & users).sum()),
    "mean_score_gain_for_users_from_3_weeks_in": float((s_broken - s_true)[late & users].mean()),
    "mean_score_change_for_non_users": float((s_broken - s_true)[late & ~users].mean()),
    "users_pushed_to_80_or_above": int(((s_broken >= 80) & (s_true < 80) & after & users).sum()),
    "true_bad_rate_of_those_pushed_up": float(truth[(s_broken >= 80) & (s_true < 80) & after & users].mean()),
    "true_bad_rate_at_80_or_above_normally": float(truth[(s_true >= 80) & after].mean()),
    "auc_all_requests_from_3_weeks_in": {"inputs intact": M.auc(truth[late], champion.predict_proba(P.X)[late]),
                                         "inputs broken": M.auc(truth[late], p_broken[late]),
                                         "fallback model without the fragile inputs": M.auc(truth[late], p_fallback[late]),
                                         "after the rule fix": M.auc(truth[late], p_fixed[late])},
}
same = lambda A: bool(np.allclose(A[md.FEATURES].to_numpy(float), P.X[md.FEATURES].to_numpy(float), equal_nan=True))
res["fix"] = {"rules_only_restores_every_input": same(X_fixed_naive),
              "rules_plus_alias_restores_every_input": same(X_fixed),
              "members_double_counted_by_rules_only_fix": int((X_fixed_naive["advance_apps_60d"] > P.X["advance_apps_60d"]).sum())}
ref_late = early.loc[early["week_due"] < "2026-10-05", "late_rate"].mean()
early["ratio_to_reference"] = early["late_rate"].rolling(2).mean() / ref_late
res["early_read_reference_late_rate"] = float(ref_late)
alerts2 = {"early read: late rate 1.2x reference (2-week average)": mon.first_alert(early, "week_due", early["ratio_to_reference"] >= 1.20)}
res["first_alert"].update({k: (None if v is None else {"week_starting": str(v.date()), "days_after_change": int((v - change).days)}) for k, v in alerts2.items()})
res["matured_performance"] = perf.round(4).to_dict("records")
res["early_read"] = early.assign(week_due=early["week_due"].astype(str)).round(4).to_dict("records")
Path("reports").mkdir(exist_ok=True)
Path("reports/incident.json").write_text(json.dumps(res, indent=2, default=float))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(3, 1, figsize=(7.6, 6.6), sharex=True)
B, O, G = "#2b6cb0", "#c05621", "#9aa5b1"
axes[0].plot(cov["week"], 100 * cov["uncategorised_dollar_share"], marker="o", color=B)
axes[0].set_ylabel("% of dollars\nuncategorised")
axes[0].set_title("Layer 1a: transactions the rules cannot read", loc="left", fontsize=10)
axes[1].plot(adv["week"], adv["mean"], marker="o", color=B)
axes[1].set_ylabel("mean cash-advance\napps per member")
axes[1].set_title("Layer 1b: the input decays as each 60-day window fills with unread rows", loc="left", fontsize=10)
wk = mon.weekly(when)
m = (when >= WATCH_FROM).to_numpy() & users
axes[2].plot(sorted(wk[m].unique()), pd.Series(s_broken[m]).groupby(wk[m].to_numpy()).mean(), marker="o", color=O, label="score served")
axes[2].plot(sorted(wk[m].unique()), pd.Series(s_true[m]).groupby(wk[m].to_numpy()).mean(), marker="o", color=G, label="score with inputs intact")
axes[2].set_ylabel("mean score,\nadvance-app users")
axes[2].set_title("What lenders saw: riskier members drifting up", loc="left", fontsize=10)
axes[2].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.axvline(change, color="#1f2933", lw=1, ls="--")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].text(change, axes[0].get_ylim()[1], " descriptor change", va="top", fontsize=8)
fig.autofmt_xdate()
fig.savefig("docs/img/incident_timeline.png", dpi=130, bbox_inches="tight")
print(json.dumps({k: res[k] for k in ["first_alert", "damage", "fix", "early_read_reference_late_rate"]}, indent=1, default=float))
print(pd.DataFrame(res["weekly_advance_apps"]).to_string(index=False))
print(pd.DataFrame(res["weekly_score"]).to_string(index=False)); print(early.tail(12).to_string(index=False)); print(perf.to_string(index=False))
