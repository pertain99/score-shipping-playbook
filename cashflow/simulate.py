"""Synthetic data for a small-dollar, short-term lending marketplace.

Everything produced here is made up. No real customer, bank or lender data is used.

The simulator produces the tables a credit modeller would actually receive, plus an
"oracle" table that could never exist in real life (true income, true default
probability, the outcome an unfunded request *would* have had). The oracle exists
only so that methods can be checked against ground truth.

Tables
------
requests      one row per loan request (funded or not), with the legacy score shown
              to lenders, the outcome fields, and two planted leakage columns
transactions  bank transactions for each borrower: messy descriptions, pending
              duplicates, a second linked account, and rows dated AFTER the request
accounts      balance snapshot taken when the borrower's bank data was pulled
audit         a synthetic protected-class label, kept apart from modelling tables
oracle        ground truth for teaching and for checking estimators
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HIST = 90          # days of history before the request
POST = 75          # days simulated after the request (outcomes, future rows)
LEAK_DAYS = 21     # how many post-request days of transactions leak into the raw file
MATURITY_DAYS = 30 # a loan is "bad" if not repaid within this many days of its due date

PAY_TYPES = np.array(["weekly", "biweekly", "semimonthly", "monthly", "gig"])
PERIODS_PER_YEAR = np.array([52.0, 26.0, 24.0, 12.0, np.nan])

EMPLOYERS = np.array([
    "NORTHWIND LOGISTICS", "ACME STAFFING", "BLUE RIVER HEALTH", "CITYWIDE TRANSIT",
    "HARBOR FOODS", "PINECREST SCHOOLS", "SUMMIT RETAIL GRP", "DELTA WAREHOUSING",
    "LAKESHORE HOSPITALITY", "REDWOOD HOME CARE", "IRONGATE SECURITY", "MAPLE DENTAL",
    "COASTAL AUTO PARTS", "BRIGHTSIDE CHILDCARE", "GRANITE CONSTRUCTION", "UNION GROCERS",
    "SILVERLINE CALL CTR", "PRAIRIE FARMS", "METRO CLEANING SVC", "EVERGREEN NURSING",
])
GIG_PLATFORMS = np.array(["RIDEHAIL DRIVER PAYOUT", "DASHDROP PAYOUT", "TASKHAND EARNINGS",
                          "PARCELRUN FLEX PAY"])
ADVANCE_APPS = np.array(["ADVANCEPAL", "EARLYPAY", "QUICKFLOAT"])
ADVANCE_APPS_NEW = np.array(["AP FIN SVCS LLC", "EP TECHNOLOGIES", "QF LENDING INC"])   # after a descriptor change
MERCHANTS = np.array(["FRESHWAY GROCERY", "VALUMART", "QUIKSTOP FUEL", "BURGER BARN", "TACO PLAZA",
                      "DOLLAR CORNER", "PHARMAPLUS", "CITY PARKING", "COFFEE HUT", "ONLINE MKTPLACE",
                      "NORTHSIDE MARKET", "SOUTHSIDE MARKET"])


@dataclass(frozen=True)
class SimConfig:
    n_requests: int = 30_000
    seed: int = 7
    start: str = "2025-07-01"
    as_of: str = "2026-12-15"          # date the data was extracted
    channel_shift: str = "2026-07-01"  # paid acquisition ramps up: population shift
    macro_shift: str = "2026-10-01"    # economy worsens: base default rate rises
    format_change: str | None = None   # date a cash-advance app changes its bank descriptor
    target_bad_rate: float = 0.22      # across all requests, funded or not
    target_fund_rate: float = 0.55


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _solve_intercept(logit_wo_intercept: np.ndarray, target: float) -> float:
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(logit_wo_intercept + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def simulate(cfg: SimConfig = SimConfig()) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    start = np.datetime64(cfg.start, "D")
    as_of = np.datetime64(cfg.as_of, "D")
    span = int((as_of - start).astype(int))

    # ------------------------------------------------------------------ borrowers
    nb = int(cfg.n_requests * 0.87)
    u = rng.random(nb)
    first_day = (span * (-1 + np.sqrt(1 + 8 * u)) / 2).astype(int)   # volume grows over time
    first_date = start + first_day
    group_b = rng.random(nb) < 0.30

    after_shift = first_date >= np.datetime64(cfg.channel_shift, "D")
    p_paid = np.where(after_shift, 0.40, 0.15)
    p_ref = np.where(after_shift, 0.18, 0.25)
    r = rng.random(nb)
    channel = np.where(r < p_paid, "paid", np.where(r < p_paid + p_ref, "referral", "organic"))

    # pay type depends on channel and (structurally) on group
    p_gig = 0.18 + 0.16 * (channel == "paid") + 0.20 * group_b
    is_gig = rng.random(nb) < p_gig
    pay_idx = rng.choice(4, size=nb, p=[0.19, 0.53, 0.17, 0.11])
    pay_idx = np.where(is_gig, 4, pay_idx)

    z = rng.normal(size=nb)                                   # financial discipline, never observed
    monthly_income = np.exp(rng.normal(np.log(2700), 0.35, nb))
    monthly_income *= np.where(is_gig, 0.85, 1.0) * np.where(group_b, 0.88, 1.0)
    income_vol = np.where(is_gig, 0.45, 0.04)
    expense_ratio = np.clip(rng.normal(1.02, 0.09, nb) - 0.04 * z, 0.75, 1.30)
    start_balance = np.exp(rng.normal(np.log(260), 1.0, nb) + 0.45 * z)
    n_apps = np.where(rng.random(nb) < _sigmoid(-1.25 - 0.8 * z + 4.0 * (expense_ratio - 1.0)),
                      rng.choice([1, 2, 3], size=nb, p=[0.6, 0.28, 0.12]), 0)
    gambler = rng.random(nb) < _sigmoid(-2.6 - 0.5 * z)
    bnpl = rng.random(nb) < 0.25
    has_rent = rng.random(nb) < 0.75
    two_accounts = rng.random(nb) < 0.15
    employer = rng.integers(0, len(EMPLOYERS), nb)
    platform = rng.integers(0, len(GIG_PLATFORMS), nb)
    southside = rng.random(nb) < np.where(group_b, 0.80, 0.20)   # a pure proxy: no causal effect
    social = 0.7 * z + np.sqrt(1 - 0.49) * rng.normal(size=nb)   # what lenders see, we do not

    # ------------------------------------------------------------------ requests
    n_second = cfg.n_requests - nb
    second_of = rng.choice(nb, size=n_second, replace=False)
    second_date = first_date[second_of] + rng.integers(150, 300, n_second)
    keep = second_date <= as_of - 1
    b_idx = np.concatenate([np.arange(nb), second_of[keep]])
    req_date = np.concatenate([first_date, second_date[keep]])
    order = np.argsort(req_date, kind="stable")
    b_idx, req_date = b_idx[order], req_date[order]
    n = len(b_idx)
    repeat = np.concatenate([np.zeros(nb, bool), np.ones(keep.sum(), bool)])[order]

    g = lambda a: a[b_idx]   # borrower trait -> request
    inc, gig, pidx = g(monthly_income), g(is_gig), g(pay_idx)

    amount = np.clip(np.round(np.exp(rng.normal(np.log(160), 0.6, n)) / 25) * 25, 50, 500)
    hist_days = np.where(rng.random(n) < 0.75, HIST, rng.integers(14, 61, n))
    hist_days = np.where(repeat, HIST, hist_days)

    D = HIST + POST
    off = np.arange(-HIST, POST)
    dates = req_date[:, None] + off[None, :]
    epoch = dates.astype("datetime64[D]").astype(np.int64)
    dom = (dates - dates.astype("datetime64[M]")).astype(np.int64) + 1
    dow = (epoch + 3) % 7                                              # Monday = 0

    # ------------------------------------------------------------------ pay schedule
    pay_dow = g(rng.choice([4, 4, 4, 3, 2], size=nb))                  # mostly Fridays
    phase = g(rng.integers(0, 14, nb))
    pay = np.zeros((n, D), bool)
    pay |= (pidx == 0)[:, None] & (dow == pay_dow[:, None])
    pay |= (pidx == 1)[:, None] & ((epoch - phase[:, None]) % 14 == 0)
    pay |= (pidx == 2)[:, None] & ((dom == 15) | (dom == 1))
    pay |= (pidx == 3)[:, None] & (dom == 3)

    # income shock: job loss or hours cut. May start before or after the request.
    macro = req_date >= np.datetime64(cfg.macro_shift, "D")
    p_shock = (0.10 + 0.06 * gig) * np.where(macro, 1.5, 1.0)
    shocked = rng.random(n) < p_shock
    shock_day = rng.integers(-35, 26, n)
    sev = np.where(shocked, rng.uniform(0.4, 1.0, n), 0.0)
    sev = np.where(sev > 0.85, 1.0, sev)
    shock_mult = np.where((off[None, :] >= shock_day[:, None]) & shocked[:, None], 1 - sev[:, None], 1.0)

    # term: about half of salaried borrowers set the due date on a payday
    term = rng.choice([7, 10, 14, 15, 21, 28, 30], size=n, p=[0.10, 0.08, 0.27, 0.10, 0.15, 0.10, 0.20])
    post_pay = pay[:, HIST + 7:HIST + 31]
    has_pay = post_pay.any(axis=1)
    aligned = (~gig) & has_pay & (rng.random(n) < 0.50)
    term = np.where(aligned, post_pay.argmax(axis=1) + 7, term)

    per_pay = inc * 12 / np.where(gig, 26.0, PERIODS_PER_YEAR[pidx])
    f32 = np.float32
    payroll = np.where(pay, per_pay[:, None] * (1 + g(income_vol)[:, None] * rng.normal(size=(n, D))), 0.0)
    payroll = np.clip(payroll, 0, None) * shock_mult
    gig_dep = (rng.random((n, D)) < 0.5 * shock_mult) * rng.gamma(2.0, (inc / 30)[:, None], (n, D))
    gig_dep = np.where(gig[:, None], gig_dep, 0.0)
    income_flow = (payroll + gig_dep).astype(f32)
    payday = pay | (gig[:, None] & (dow == 1))                 # gig workers: weekly cash-out rhythm

    # other credits that are NOT income
    p2p_in = ((rng.random((n, D)) < 0.02) * rng.gamma(2.0, 40.0, (n, D))).astype(f32)
    refund_day = rng.integers(0, D, n)
    tax = np.zeros((n, D), f32)
    has_tax = rng.random(n) < 0.06
    tax[np.arange(n)[has_tax], refund_day[has_tax]] = rng.uniform(600, 2600, has_tax.sum())
    apps = g(n_apps)
    adv_amt = (apps * rng.uniform(60, 160, n)).astype(f32)
    pre_payday = np.zeros((n, D), bool)
    pre_payday[:, :-3] = payday[:, 3:]
    advance_in = np.where(pre_payday & (apps > 0)[:, None] & (rng.random((n, D)) < 0.8), adv_amt[:, None], 0).astype(f32)
    advance_out = np.where(payday & (apps > 0)[:, None], adv_amt[:, None] * 1.06, 0).astype(f32)
    win = np.where(g(gambler)[:, None] & (rng.random((n, D)) < 0.02), rng.gamma(2.0, 60.0, (n, D)), 0).astype(f32)

    # fixed outflows
    rent_dom = g(rng.choice([1, 1, 1, 3, 5], size=nb))
    rent_amt = inc * g(rng.uniform(0.28, 0.38, nb))
    rent_due = (dom == rent_dom[:, None]) & g(has_rent)[:, None]
    util = np.where(dom == g(rng.integers(6, 27, nb))[:, None], g(rng.uniform(60, 180, nb))[:, None], 0).astype(f32)
    phone = np.where(dom == g(rng.integers(6, 27, nb))[:, None], g(rng.uniform(40, 95, nb))[:, None], 0).astype(f32)
    subs = np.where(dom == g(rng.integers(2, 27, nb))[:, None], g(rng.choice([9.99, 15.49, 22.99], nb))[:, None], 0).astype(f32)
    bnpl_out = np.where(g(bnpl)[:, None] & (epoch % 14 == g(rng.integers(0, 14, nb))[:, None]),
                        g(rng.uniform(25, 60, nb))[:, None], 0).astype(f32)
    fixed_monthly = (np.where(g(has_rent), rent_amt, 0) + 250 + apps * 8)
    disc_monthly = np.clip(g(expense_ratio) * inc - fixed_monthly, 300, None)
    boost = np.zeros((n, D), f32)
    for k in range(3):
        boost[:, k:] += payday[:, :D - k]
    disc_base = ((rng.random((n, D)) < 0.62) * rng.gamma(1.6, (disc_monthly / 30 / 0.62 / 1.6)[:, None], (n, D))
                 * (1 + 0.5 * np.clip(boost, 0, 1))).astype(f32) / 1.12
    gamble = np.where(g(gambler)[:, None] & (rng.random((n, D)) < 0.12), rng.gamma(2.0, 35.0, (n, D)), 0).astype(f32)
    # the reason many people ask for a small loan: an unplanned bill shortly before the request
    emergency = np.zeros((n, D), f32)
    has_em = rng.random(n) < 0.40
    emergency[np.arange(n)[has_em], HIST - rng.integers(1, 11, n)[has_em]] = rng.uniform(150, 600, has_em.sum())

    # ------------------------------------------------------------------ pre-request cash flow
    bal = g(start_balance).astype(np.float64)
    eod = np.zeros((n, D), f32)
    od_fee = np.zeros((n, D), f32)
    nsf_fee = np.zeros((n, D), f32)
    rent_paid = np.zeros((n, D), f32)
    disc = np.zeros((n, D), f32)

    def step(d, extra_in=0.0, extra_out=0.0):
        nonlocal bal
        inflow = income_flow[:, d] + p2p_in[:, d] + tax[:, d] + advance_in[:, d] + win[:, d] + extra_in
        bal = bal + inflow
        rent_try = np.where(rent_due[:, d], rent_amt, 0.0)
        bounced = (rent_try > 0) & (bal < 0.5 * rent_try)
        rent_paid[:, d] = np.where(bounced, 0.0, rent_try)
        nsf_fee[:, d] = np.where(bounced, 34.0, 0.0)
        disc[:, d] = disc_base[:, d] * np.where(bal < 0, 0.35, 1.0)
        out = (rent_paid[:, d] + util[:, d] + phone[:, d] + subs[:, d] + bnpl_out[:, d] + advance_out[:, d]
               + disc[:, d] + gamble[:, d] + emergency[:, d] + nsf_fee[:, d] + extra_out)
        bal = bal - out
        fee = np.where((bal < 0) & (out > 0) & (rng.random(n) < 0.35), 34.0, 0.0)
        od_fee[:, d] = fee
        bal = bal - fee
        eod[:, d] = bal

    for d in range(HIST):
        step(d)
    bal_at_request = bal.copy()

    # ------------------------------------------------------------------ truth, legacy score, funding
    vis = off[None, :HIST] >= -hist_days[:, None]                 # history the platform can see
    avg_bal90 = np.where(vis, eod[:, :HIST], np.nan)
    avg_bal90 = np.nanmean(avg_bal90, axis=1)
    od90 = ((od_fee[:, :HIST] + nsf_fee[:, :HIST]) > 0).__and__(vis).sum(axis=1)
    dep90 = (np.where(vis, income_flow[:, :HIST] + p2p_in[:, :HIST] + tax[:, :HIST] + advance_in[:, :HIST], 0)
             .sum(axis=1) * 90 / hist_days)
    zs = lambda x: (x - x.mean()) / x.std()
    # "today's score": three coarse 90-day aggregates, no notion of income, timing or trend
    v1 = (0.30 * zs(np.minimum(od90 * 90 / hist_days, 12)) - 0.55 * zs(np.log1p(np.clip(avg_bal90, 0, None)))
          - 0.45 * zs(np.log1p(dep90)))
    legacy_score = np.clip(np.round(100 * (1 - _sigmoid(-0.9 + 1.1 * v1))), 1, 99).astype(int)

    bal14 = eod[:, HIST - 14:HIST].mean(axis=1)
    od30 = ((od_fee[:, HIST - 30:HIST] + nsf_fee[:, HIST - 30:HIST]) > 0).sum(axis=1)
    due_idx = HIST + term
    last_pay_before_due = np.array([np.max(np.nonzero(row[:di + 1])[0], initial=-1) for row, di in zip(pay, due_idx)])
    pay_gap = np.where(last_pay_before_due >= 0, due_idx - last_pay_before_due, 14)
    pay_gap = np.where(gig, 5, np.minimum(pay_gap, 16))
    pre_shock = np.where(shocked & (shock_day < 0), sev, 0.0)
    post_shock = np.where(shocked & (shock_day >= 0) & (shock_day < term), sev, 0.0)
    logit = (0.55 * np.log(amount / (inc / 2)) - 0.9 * np.tanh((bal14 - amount) / 400) + 0.22 * np.minimum(od30, 6)
             + 1.6 * pre_shock + 2.3 * post_shock - 0.55 * g(z) + 0.35 * apps + 0.075 * (pay_gap - 5)
             + 0.35 * gig + 0.5 * g(gambler) + 0.35 * macro)
    true_pd = _sigmoid(logit + _solve_intercept(logit, cfg.target_bad_rate))
    bad = rng.random(n) < true_pd

    fund_logit = 0.075 * (legacy_score - 60) + 0.8 * g(social) - 0.5 * np.log(amount / 150)
    funded = rng.random(n) < _sigmoid(fund_logit + _solve_intercept(fund_logit, cfg.target_fund_rate))

    # ------------------------------------------------------------------ outcomes
    rr = rng.random(n)
    good_delay = np.where(rr < 0.20, -rng.integers(1, 4, n), np.where(rr < 0.88, 0, rng.integers(1, 26, n)))
    bad_delay = np.where(rng.random(n) < 0.30, rng.integers(MATURITY_DAYS + 1, 150, n), 10_000)
    repay_off = term + np.where(bad, bad_delay, good_delay)
    due_date = req_date + term
    repaid_date = req_date + np.minimum(repay_off, 9_000)
    repaid_known = funded & (repay_off < 9_000) & (repaid_date <= as_of)

    # ------------------------------------------------------------------ post-request cash flow
    disb = np.zeros((n, D), f32)
    disb[np.arange(n)[funded], HIST] = amount[funded]
    repay = np.zeros((n, D), f32)
    in_win = funded & (repay_off < POST) & (repay_off >= 0)
    repay[np.arange(n)[in_win], HIST + repay_off[in_win]] = amount[in_win]
    for d in range(HIST, D):
        step(d, extra_in=disb[:, d], extra_out=repay[:, d])

    # ------------------------------------------------------------------ transactions (long)
    def emit(mat, sign, desc_fn, acct="chk", card=False):
        mat = np.where(vis_all, mat, 0)
        i, d = np.nonzero(mat)
        return pd.DataFrame({"r": i, "d": d, "amount": np.round(sign * mat[i, d].astype(np.float64), 2),
                             "description": desc_fn(i, d), "acct": acct, "card": card})

    vis_all = (off[None, :] >= -hist_days[:, None]) & (off[None, :] < LEAK_DAYS) & (dates <= as_of)
    emp, plat = g(employer), g(platform)
    ref = lambda k: rng.integers(10_000, 99_999, k).astype(str)
    payroll_tpl = np.array(["ACH DEP {} PAYROLL PPD ID:", "DIRECT DEP {} DIR DEP REF", "{} PAYROLL ACH CR"])
    emp_tpl = g(rng.integers(0, 3, nb))

    def d_payroll(i, d):
        base = np.char.replace(payroll_tpl[emp_tpl[i]], "{}", "")
        left = np.where(emp_tpl[i] == 2, np.char.add(EMPLOYERS[emp[i]], " PAYROLL ACH CR "),
                        np.char.add(np.char.add(np.where(emp_tpl[i] == 0, "ACH DEP ", "DIRECT DEP "), EMPLOYERS[emp[i]]),
                                    np.where(emp_tpl[i] == 0, " PAYROLL PPD ID:", " DIR DEP REF ")))
        benefit = pidx[i] == 3
        left = np.where(benefit, "US TREAS BENEFIT PMT XXSOC SEC ", left)
        return np.char.add(left, ref(len(i)))

    fmt_day = None if cfg.format_change is None else np.datetime64(cfg.format_change, "D")

    def app_name(i, d, kind):
        nm = ADVANCE_APPS[(i + d) % np.maximum(apps[i], 1) % 3]
        out = np.char.add(nm, kind)
        if fmt_day is not None:                                  # the apps change their bank descriptor
            new = np.char.add(ADVANCE_APPS_NEW[(i + d) % np.maximum(apps[i], 1) % 3],
                              " ACH CR" if "CREDIT" in kind else " ACH DR")
            out = np.where(dates[i, d] >= fmt_day, new, out)
        return out

    p2p_names = np.array(["ZAPPAY FROM ", "CASHLINK P2P FROM ", "ZAPPAY PAYMENT FROM "])
    first_names = np.array(["MARIA G", "JAMES T", "DEVON R", "PRIYA S", "CHRIS L", "ANA M", "TYRONE W", "LEE K"])
    merchant_p = np.array([0.16, 0.14, 0.12, 0.09, 0.08, 0.09, 0.05, 0.04, 0.09, 0.06, 0.04, 0.04])

    def d_merchant(i, d):
        m = rng.choice(len(MERCHANTS), size=len(i), p=merchant_p)
        local = rng.random(len(i)) < 0.18                        # neighbourhood store, the planted proxy
        m = np.where(local, np.where(g(southside)[i], 11, 10), m)
        return np.char.add(np.char.add("POS DEBIT ", MERCHANTS[m]), np.char.add(" #", ref(len(i))))

    const = lambda s: (lambda i, d: np.full(len(i), s, dtype=object))
    parts = [
        emit(payroll, +1, d_payroll),
        emit(gig_dep, +1, lambda i, d: np.char.add(GIG_PLATFORMS[plat[i]], np.char.add(" ", ref(len(i))))),
        emit(p2p_in, +1, lambda i, d: np.char.add(p2p_names[rng.integers(0, 3, len(i))], first_names[rng.integers(0, 8, len(i))])),
        emit(tax, +1, const("IRS TREAS 310 TAX REF")),
        emit(advance_in, +1, lambda i, d: app_name(i, d, " ADVANCE CREDIT")),
        emit(win, +1, const("BETKINGS WINNINGS PAYOUT")),
        emit(disb, +1, const("COMMUNITY LOAN DISBURSEMENT")),
        emit(rent_paid, -1, lambda i, d: np.char.add("RENT PMT GREYSTONE PROP ", ref(len(i)))),
        emit(util, -1, const("CITY POWER & LIGHT AUTOPAY")),
        emit(phone, -1, const("MOBILEONE WIRELESS BILL")),
        emit(subs, -1, const("STREAMFLIX SUBSCRIPTION")),
        emit(bnpl_out, -1, const("SPLITPAY INSTALLMENT")),
        emit(advance_out, -1, lambda i, d: app_name(i, d, " REPAYMENT DEBIT")),
        emit(disc, -1, d_merchant, card=True),
        emit(gamble, -1, const("BETKINGS SPORTSBOOK"), card=True),
        emit(emergency, -1, lambda i, d: np.where((i + d) % 2 == 0, "AUTO REPAIR CTR", "URGENT CARE CLINIC"), card=True),
        emit(od_fee, -1, const("OVERDRAFT FEE")),
        emit(nsf_fee, -1, const("RETURNED ITEM FEE INSUFFICIENT FUNDS")),
        emit(repay, -1, const("COMMUNITY LOAN REPAYMENT")),
    ]
    tx = pd.concat(parts, ignore_index=True)
    tx["status"] = "posted"

    # second linked account: transfers between own accounts show up as a credit AND a debit
    two = g(two_accounts)
    k = rng.poisson(2.2, n) * two
    ri = np.repeat(np.arange(n), k)
    di = rng.integers(0, D, len(ri))
    ok = vis_all[ri, di]
    ri, di = ri[ok], di[ok]
    amt = np.round(rng.uniform(40, 400, len(ri)), 2)
    back = rng.random(len(ri)) < 0.6                            # money coming back into checking
    xfer = pd.concat([
        pd.DataFrame({"r": ri, "d": di, "amount": np.where(back, amt, -amt),
                      "description": np.where(back, "ONLINE TRANSFER FROM SAV ...4471", "ONLINE TRANSFER TO SAV ...4471"),
                      "acct": "chk", "card": False, "status": "posted"}),
        pd.DataFrame({"r": ri, "d": di, "amount": np.where(back, -amt, amt),
                      "description": np.where(back, "ONLINE TRANSFER TO CHK ...9020", "ONLINE TRANSFER FROM CHK ...9020"),
                      "acct": "sav", "card": False, "status": "posted"}),
    ])
    # transfers are extra flows on top of the simulated checking balance; they net to zero by design
    tx = pd.concat([tx, xfer], ignore_index=True)

    # pending duplicates of card purchases: the pending row is NOT money that has moved yet
    card_rows = tx.index[tx["card"].to_numpy()]
    dup = tx.loc[rng.choice(card_rows, size=int(0.03 * len(card_rows)), replace=False)].copy()
    dup["status"] = "pending"
    dup["d"] = np.maximum(dup["d"] - rng.integers(1, 3, len(dup)), 0)
    dup["amount"] = np.round(dup["amount"] * rng.choice([1.0, 1.0, 0.85], len(dup)), 2)
    dup = dup[vis_all[dup["r"].to_numpy(), dup["d"].to_numpy()]]
    tx = pd.concat([tx, dup], ignore_index=True)

    borrower_ids = np.char.add("B", np.char.zfill(b_idx.astype(str), 6))
    request_ids = np.char.add("R", np.char.zfill(np.arange(n).astype(str), 6))
    tx["borrower_id"] = borrower_ids[tx["r"].to_numpy()]
    tx["account_id"] = np.char.add(np.char.add(tx["borrower_id"].to_numpy().astype(str), "-"), tx["acct"].to_numpy().astype(str))
    tx["posted_at"] = dates[tx["r"].to_numpy(), tx["d"].to_numpy()]
    tx = (tx.sort_values(["borrower_id", "posted_at"], kind="stable")
            .drop(columns=["r", "d", "acct", "card"]).reset_index(drop=True))
    tx.insert(0, "txn_id", np.char.add("T", np.char.zfill(np.arange(len(tx)).astype(str), 8)))
    tx["description"] = tx["description"].astype(str)

    # ------------------------------------------------------------------ requests table
    secs = rng.integers(6 * 3600, 23 * 3600, n)
    requested_at = req_date.astype("datetime64[s]") + secs
    matured = funded & (due_date + MATURITY_DAYS <= as_of)
    days_since_due = (as_of - due_date).astype(int)
    late_now = funded & ~repaid_known & (days_since_due > 0)
    collections = np.where(late_now, rng.poisson(np.clip(days_since_due / 12, 0.3, 8)), 0)      # leak: post-outcome
    was_late = funded & (repay_off > term) & (due_date < as_of)
    collections = np.where(was_late & ~late_now, rng.poisson(0.6, n), collections)
    churned = funded & bad & (due_date < as_of)
    last_login = np.where(churned, rng.integers(20, 200, n), rng.integers(0, 45, n))            # leak: extract-time snapshot
    last_login = np.minimum(last_login, (as_of - req_date).astype(int))

    requests = pd.DataFrame({
        "request_id": request_ids, "borrower_id": borrower_ids, "requested_at": requested_at,
        "amount": amount, "term_days": term, "channel": g(channel), "score_at_request": legacy_score,
        "funded": funded,
        "funded_at": np.where(funded, requested_at + rng.integers(600, 86_000, n), np.datetime64("NaT", "s")),
        "due_date": np.where(funded, due_date, np.datetime64("NaT", "D")).astype("datetime64[ns]"),
        "repaid_at": np.where(repaid_known, repaid_date, np.datetime64("NaT", "D")).astype("datetime64[ns]"),
        "collections_contacts": collections,
        "last_login_days_ago": last_login,
    })
    accounts = pd.DataFrame({
        "request_id": request_ids, "borrower_id": borrower_ids,
        "account_id": np.char.add(borrower_ids, "-chk"),
        "pulled_at": requested_at, "balance_at_pull": np.round(bal_at_request, 2),
        "history_days": hist_days,
    })
    audit = pd.DataFrame({"borrower_id": np.char.add("B", np.char.zfill(np.arange(nb).astype(str), 6)),
                          "group": np.where(group_b, "B", "A")})
    oracle = pd.DataFrame({
        "request_id": request_ids, "true_pd": true_pd, "would_be_bad": bad, "matured": matured,
        "true_monthly_income": inc, "pay_type": PAY_TYPES[pidx], "income_shock": shocked,
        "shock_day": np.where(shocked, shock_day, np.nan), "shock_severity": sev,
        "n_advance_apps": apps, "gambler": g(gambler), "pay_gap_days": pay_gap,
        "lender_private_signal": g(social), "southside": g(southside),
    })
    return {"requests": requests, "transactions": tx, "accounts": accounts, "audit": audit, "oracle": oracle}


def save(tables: dict[str, pd.DataFrame], out_dir: str) -> None:
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--n", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    t = simulate(SimConfig(n_requests=a.n, seed=a.seed))
    save(t, a.out)
    for name, df in t.items():
        print(f"{name:13s} {len(df):>9,} rows")
