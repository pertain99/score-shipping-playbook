"""Point-in-time features from bank transactions.

Rule of the module: a feature for a request may only use what was knowable when the
request was made. Concretely, a transaction is used only if

    status == "posted"  and  request_date - window <= posted_at < request_date

Same-day rows are excluded because same-day posting is incomplete at request time.
`tests/test_no_leakage.py` enforces this by corrupting every later row and checking
that no feature moves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import categorize
from .categorize import NOT_INCOME, categorise

WINDOW = 90
DAYS_PER_MONTH = 30.44
CADENCES = {7: (6, 8), 14: (13, 16), 30: (27, 33)}   # weekly, biweekly/semimonthly, monthly


def as_of_join(requests: pd.DataFrame, transactions: pd.DataFrame, window: int) -> pd.DataFrame:
    """Attach each posted transaction to the request(s) whose look-back window contains it."""
    req = requests[["request_id", "borrower_id", "requested_at"]].copy()
    req["req_day"] = req["requested_at"].dt.normalize()
    tx = transactions.loc[transactions["status"] == "posted",
                          ["borrower_id", "account_id", "posted_at", "amount", "description"]]
    j = tx.merge(req[["request_id", "borrower_id", "req_day"]], on="borrower_id", how="inner")
    j["days_before"] = (j["req_day"] - j["posted_at"]).dt.days
    j = j[(j["days_before"] >= 1) & (j["days_before"] <= window)]
    j["key"], j["cat"] = categorise(j["description"])
    return j.drop(columns=["description", "posted_at", "req_day"])


def _income_streams(j: pd.DataFrame) -> pd.DataFrame:
    """One row per (request, counterparty) for credits that could be income."""
    cr = j[(j["amount"] > 0) & ~j["cat"].isin(NOT_INCOME)].sort_values(
        ["request_id", "key", "days_before"], ascending=[True, True, False])
    grp = cr.groupby(["request_id", "key"], sort=False)
    cr = cr.assign(gap=-grp["days_before"].diff())
    s = cr.groupby(["request_id", "key"], sort=False).agg(
        cat=("cat", "first"), n=("amount", "size"), med_amt=("amount", "median"),
        sd_amt=("amount", "std"), med_gap=("gap", "median"), last_seen=("days_before", "min"),
        first_seen=("days_before", "max"),
        sum30=("amount", lambda a: 0.0),  # placeholder, filled below (vectorised)
    ).reset_index()
    last30 = cr[cr["days_before"] <= 30].groupby(["request_id", "key"])["amount"].sum()
    prev60 = cr[cr["days_before"] > 30].groupby(["request_id", "key"])["amount"].sum()
    s = s.drop(columns="sum30").join(last30.rename("sum30"), on=["request_id", "key"]) \
         .join(prev60.rename("sum_prev"), on=["request_id", "key"]).fillna({"sum30": 0.0, "sum_prev": 0.0})
    cv = (s["sd_amt"] / s["med_amt"]).fillna(0.0)
    period = pd.Series(np.nan, index=s.index)
    for p, (lo, hi) in CADENCES.items():
        period = period.mask(s["med_gap"].between(lo, hi), p)
    # three sightings confirm a cadence; two are enough when the description itself says payroll
    need = np.where((period == 30) | (s["cat"] == "payroll"), 2, 3)
    s["periodic"] = period.notna() & (s["n"] >= need) & (cv < 0.35)
    s["period"] = period.where(s["periodic"])
    # a periodic stream is "active" if the next deposit is not yet clearly overdue
    s["active"] = s["periodic"] & (s["last_seen"] <= 1.25 * s["period"] + 2)
    s["stopped"] = s["periodic"] & ~s["active"]
    s["monthly"] = np.where(s["active"], s["med_amt"] * DAYS_PER_MONTH / s["med_gap"], 0.0)
    s["irregular"] = ~s["periodic"] & (s["cat"].isin(["gig", "payroll"]) | (s["n"] >= 6))
    s["confirmed"] = s["periodic"] & (s["n"] >= 3)
    return s


def build_features(requests: pd.DataFrame, transactions: pd.DataFrame, accounts: pd.DataFrame,
                   window: int = WINDOW) -> pd.DataFrame:
    """Return one row of features per request, indexed like `requests`."""
    j = as_of_join(requests, transactions, window)
    rid = requests["request_id"]
    out = pd.DataFrame(index=pd.Index(rid, name="request_id"))
    pos = pd.Series(np.arange(len(rid)), index=rid.to_numpy())
    n = len(rid)

    acct = accounts.set_index("request_id").reindex(rid)
    hist = np.minimum(acct["history_days"].to_numpy(), window).astype(float)
    out["history_days"] = hist
    out["amount"] = requests["amount"].to_numpy()
    out["term_days"] = requests["term_days"].to_numpy()

    chk = j[j["account_id"].str.endswith("-chk")]
    flows = chk[chk["cat"] != "own_transfer"]            # money that really entered or left the household

    # ---------------------------------------------------------------- income
    s = _income_streams(flows)
    per = s[s["periodic"]]
    irr = s[s["irregular"]]
    scale30 = pd.Series(DAYS_PER_MONTH / np.minimum(hist, 30), index=rid.to_numpy())
    inc_periodic = per.groupby("request_id")["monthly"].sum().reindex(rid, fill_value=0.0).to_numpy()
    irr30 = irr.groupby("request_id")["sum30"].sum().reindex(rid, fill_value=0.0).to_numpy()
    irr_prev = irr.groupby("request_id")["sum_prev"].sum().reindex(rid, fill_value=0.0).to_numpy()
    inc_irregular = irr30 * scale30.to_numpy()
    out["est_monthly_income"] = inc_periodic + inc_irregular
    out["income_periodic_share"] = np.divide(inc_periodic, out["est_monthly_income"],
                                             out=np.zeros(n), where=out["est_monthly_income"].to_numpy() > 0)
    out["n_income_sources"] = (s[s["periodic"] | s["irregular"]].groupby("request_id").size()
                               .reindex(rid, fill_value=0).to_numpy())
    conf = per[per["active"]].groupby("request_id")["confirmed"].max().reindex(rid).to_numpy()
    # 2 = a cadence seen at least three times, 1 = income found but pattern unconfirmed, 0 = none found
    out["income_confidence"] = np.where(conf == True, 2, np.where(out["est_monthly_income"].to_numpy() > 0, 1, 0))  # noqa: E712
    out["income_stopped"] = per.groupby("request_id")["stopped"].max().reindex(rid, fill_value=False).to_numpy().astype(int)
    prev_days = np.clip(hist - 30, 1, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        trend = (irr30 / 30) / (irr_prev / prev_days)
    out["irregular_income_trend"] = np.where((irr_prev > 0) & (hist >= 45), np.clip(trend, 0, 5), np.nan)

    inc_rows = flows.merge(s.loc[s["periodic"] | s["irregular"], ["request_id", "key"]], on=["request_id", "key"])
    out["days_since_income"] = inc_rows.groupby("request_id")["days_before"].min().reindex(rid).to_numpy()
    wk = inc_rows.assign(week=(inc_rows["days_before"] - 1) // 7).groupby(["request_id", "week"])["amount"].sum()
    wk = wk.unstack(fill_value=0.0).reindex(rid, fill_value=0.0)
    n_weeks = np.clip(np.floor(hist / 7), 1, None)
    wk_vals = wk.to_numpy()
    week_ok = np.arange(wk_vals.shape[1])[None, :] < n_weeks[:, None]
    wk_mean = np.where(week_ok, wk_vals, 0).sum(1) / n_weeks
    wk_sd = np.sqrt(np.where(week_ok, (wk_vals - wk_mean[:, None]) ** 2, 0).sum(1) / n_weeks)
    out["weekly_income_cv"] = np.where(wk_mean > 0, wk_sd / np.where(wk_mean > 0, wk_mean, 1), np.nan)

    # where does the due date fall in the pay cycle? (largest active periodic stream)
    main = per[per["active"]].sort_values("monthly", ascending=False).drop_duplicates("request_id").set_index("request_id")
    p_main = main["period"].reindex(rid).to_numpy()
    last_main = main["last_seen"].reindex(rid).to_numpy()
    out["due_days_after_payday"] = np.where(np.isnan(p_main), np.nan,
                                            (requests["term_days"].to_numpy() + last_main) % p_main)

    # ---------------------------------------------------------------- balances (rebuilt backwards)
    day = chk["days_before"].to_numpy() - 1
    net = np.zeros((n, window))
    np.add.at(net, (pos.reindex(chk["request_id"]).to_numpy(), day), chk["amount"].to_numpy())
    bal0 = acct["balance_at_pull"].to_numpy()
    # end-of-day balance k days before the request = balance at pull minus everything that posted after it
    eod = bal0[:, None] - np.concatenate([np.zeros((n, 1)), np.cumsum(net, axis=1)[:, :-1]], axis=1)
    seen = np.arange(window)[None, :] < hist[:, None]
    eod = np.where(seen, eod, np.nan)

    def win(a, k, fn):
        return fn(a[:, :k], axis=1)

    def mean_or_nan(a):                                   # nanmean without the all-NaN warning
        cnt = (~np.isnan(a)).sum(axis=1)
        return np.where(cnt > 0, np.nansum(a, axis=1) / np.maximum(cnt, 1), np.nan)

    out["balance_at_pull"] = bal0
    out["avg_balance_14d"] = win(eod, 14, np.nanmean)
    out["min_balance_14d"] = win(eod, 14, np.nanmin)
    out["avg_balance_90d"] = np.nanmean(eod, axis=1)
    out["days_negative_30d"] = np.nansum(eod[:, :30] < 0, axis=1)
    out["balance_trend"] = win(eod, 7, np.nanmean) - mean_or_nan(eod[:, 21:28])
    out["cushion_after_loan"] = out["avg_balance_14d"] - out["amount"]

    # ---------------------------------------------------------------- distress, obligations, behaviour
    def count(cat, days, col="amount", how="size"):
        m = flows[(flows["cat"].isin(cat if isinstance(cat, (list, set)) else [cat])) & (flows["days_before"] <= days)]
        g = m.groupby("request_id")[col]
        r = g.size() if how == "size" else g.sum().abs()
        return r.reindex(rid, fill_value=0).to_numpy().astype(float)

    out["overdraft_fees_30d"] = count(["fee_overdraft", "fee_nsf"], 30)
    out["overdraft_fees_90d"] = count(["fee_overdraft", "fee_nsf"], 90) * window / hist
    out["nsf_returned_30d"] = count("fee_nsf", 30)
    out["advance_txns_30d"] = count(["advance_in", "advance_out"], 30)
    adv = flows[flows["cat"].isin(["advance_in", "advance_out"]) & (flows["days_before"] <= 60)]
    app = adv["key"].str.split().str[0]
    out["advance_apps_60d"] = (adv.assign(app=app.map(lambda k: categorize.ALIASES.get(k, k))).groupby("request_id")["app"].nunique()
                               .reindex(rid, fill_value=0).to_numpy())
    out["advance_repaid_30d"] = count("advance_out", 30, how="sum")
    out["bnpl_txns_30d"] = count("bnpl", 30)
    debits90 = flows[flows["amount"] < 0].groupby("request_id")["amount"].sum().abs().reindex(rid, fill_value=0).to_numpy()
    gamb = count("gambling", 90, how="sum")
    out["gambling_share_90d"] = np.divide(gamb, debits90, out=np.zeros(n), where=debits90 > 0)
    recent = flows[(flows["amount"] < 0) & (flows["days_before"] <= 10) & ~flows["cat"].isin(["rent"])]
    out["largest_debit_10d"] = recent.groupby("request_id")["amount"].min().abs().reindex(rid, fill_value=0).to_numpy()
    fixed = count(["rent", "utilities", "phone", "subscription", "bnpl"], 30, how="sum") + out["advance_repaid_30d"]
    inc = out["est_monthly_income"].to_numpy()
    out["obligations_to_income"] = np.where(inc > 0, np.clip(fixed * scale30.to_numpy() / np.where(inc > 0, inc, 1), 0, 5), np.nan)
    out["amount_to_income"] = np.where(inc > 0, np.clip(out["amount"].to_numpy() / np.where(inc > 0, inc, 1), 0, 2), np.nan)
    rent = flows[flows["cat"] == "rent"].groupby("request_id")["days_before"].agg(["min", "size"]).reindex(rid)
    out["rent_overdue"] = ((rent["size"].fillna(0) >= 1) & (rent["min"] > 35)).to_numpy().astype(int)
    out["txn_count_90d"] = flows.groupby("request_id").size().reindex(rid, fill_value=0).to_numpy() * window / hist

    # ---------------------------------------------------------------- baseline ("today's score") inputs
    credits = flows[(flows["amount"] > 0) & (flows["cat"] != "platform_loan")]
    out["deposits_90d"] = credits.groupby("request_id")["amount"].sum().reindex(rid, fill_value=0).to_numpy() * window / hist

    # ---------------------------------------------------------------- a proxy feature, kept for the fair-lending check
    card = flows[flows["cat"] == "card"]
    south = card[card["key"].str.contains("SOUTHSIDE")].groupby("request_id").size().reindex(rid, fill_value=0)
    out["southside_market_share"] = (south / card.groupby("request_id").size().reindex(rid).clip(lower=1)).fillna(0).to_numpy()
    return out.reset_index()


BASELINE = ["avg_balance_90d", "deposits_90d", "overdraft_fees_90d"]
PROXY = ["southside_market_share"]
CASHFLOW = [
    "est_monthly_income", "income_confidence", "income_periodic_share", "n_income_sources", "income_stopped", "irregular_income_trend",
    "days_since_income", "weekly_income_cv", "due_days_after_payday", "balance_at_pull", "avg_balance_14d",
    "min_balance_14d", "days_negative_30d", "balance_trend", "cushion_after_loan", "overdraft_fees_30d",
    "nsf_returned_30d", "advance_txns_30d", "advance_apps_60d", "advance_repaid_30d", "bnpl_txns_30d",
    "gambling_share_90d", "largest_debit_10d", "obligations_to_income", "amount_to_income", "rent_overdue",
    "txn_count_90d", "history_days", "amount", "term_days",
]
