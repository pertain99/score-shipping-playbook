"""Reasons for a score, in words.

A lender who takes adverse action has to give the applicant the specific principal reasons.
"The algorithm said so" is not a reason. Here each prediction is split into per-input
contributions (TreeSHAP, exact for tree models). Inputs that say the same thing are grouped
into one reason family, the families that pushed risk UP the most are kept, and each maps to
a sentence a member can read.

Two rules learned the hard way:
* Group before ranking. Otherwise "low balance" appears three times under three input names.
* A missing input needs its own wording. "Your due date falls well after your payday" is
  false when no payday was found; the honest reason is that no regular payday was found.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# family -> (reason shown to the member, short note for the lender view, inputs in the family)
FAMILIES: dict[str, tuple[str, str, list[str]]] = {
    "balance_low": ("Your recent account balance is low compared with the amount requested", "Low balance vs amount",
                    ["cushion_after_loan", "avg_balance_14d", "min_balance_14d", "balance_at_pull", "avg_balance_90d"]),
    "balance_falling": ("Your account balance has been falling over the last month", "Falling balance", ["balance_trend"]),
    "overdrawn": ("Your account was overdrawn or charged overdraft fees recently", "Recent overdrafts",
                  ["days_negative_30d", "overdraft_fees_30d", "overdraft_fees_90d", "nsf_returned_30d"]),
    "income_low": ("The regular income we could identify in your account is low", "Low identified income",
                   ["est_monthly_income", "deposits_90d"]),
    "income_unsteady": ("Your income deposits are irregular or have recently dropped", "Unsteady income",
                        ["weekly_income_cv", "income_periodic_share", "income_confidence", "n_income_sources",
                         "irregular_income_trend", "income_stopped", "days_since_income"]),
    "pay_timing": ("The due date you chose falls well after your payday", "Due date far from payday",
                   ["due_days_after_payday"]),
    "amount_high": ("The amount requested is high compared with your monthly income", "High amount vs income",
                    ["amount", "amount_to_income", "term_days"]),
    "obligations": ("Your regular bills and repayments take up a large share of your income", "High fixed obligations",
                    ["obligations_to_income", "bnpl_txns_30d", "rent_overdue"]),
    "advances": ("You have used cash-advance services often in recent weeks", "Cash-advance use",
                 ["advance_apps_60d", "advance_txns_30d", "advance_repaid_30d"]),
    "large_payment": ("There was an unusually large payment from your account recently", "Large recent payment",
                      ["largest_debit_10d"]),
    "betting": ("A notable share of your spending goes to betting", "Betting spend", ["gambling_share_90d"]),
    "thin_history": ("We have only a short or thin history of your bank account", "Short bank history",
                     ["history_days", "txn_count_90d"]),
}
# wording to use instead when the family's lead input is missing
WHEN_MISSING = {
    "pay_timing": ("We could not identify a regular payday in your account", "No regular payday found"),
    "income_low": ("We could not identify regular income in your account", "No income identified"),
}
FAMILY_OF = {inp: fam for fam, (_, _, inputs) in FAMILIES.items() for inp in inputs}


def contributions(model, X: pd.DataFrame, cols) -> pd.DataFrame:
    """Per-input contributions to the log-odds of bad. Rows sum (with the base) to the model's raw output."""
    c = model.booster_.predict(X[cols], pred_contrib=True)
    out = pd.DataFrame(c[:, :-1], columns=cols, index=X.index)
    out["_base"] = c[:, -1]
    return out


def by_family(contrib: pd.DataFrame) -> pd.DataFrame:
    c = contrib.drop(columns="_base")
    return c.T.groupby(c.columns.map(lambda k: FAMILY_OF.get(k, k))).sum().T


def top_reasons(contrib_row: pd.Series, values_row: pd.Series, k: int = 4, min_share: float = 0.05) -> list[dict]:
    """The reason families that raised this applicant's risk the most, largest first."""
    c = contrib_row.drop("_base")
    fam = c.groupby(c.index.map(lambda n: FAMILY_OF.get(n, n))).sum()
    up = fam[fam > 0].sort_values(ascending=False)
    total = up.sum()
    out = []
    for name, v in up.head(k).items():
        if total <= 0 or v / total < min_share:
            continue
        member, lender, inputs = FAMILIES[name]
        lead = c[inputs].idxmax()                              # the input inside the family that mattered most
        value = values_row[lead]
        if name in WHEN_MISSING and pd.isna(values_row[inputs[0]]):
            member, lender = WHEN_MISSING[name]
        out.append({"family": name, "contribution": float(v), "member_reason": member, "lender_note": lender,
                    "lead_input": lead, "lead_value": None if pd.isna(value) else round(float(value), 2)})
    return out


def reason_frequency(contrib: pd.DataFrame, k: int = 4) -> pd.Series:
    """Share of applicants for whom each family is among the top-k reasons. A sanity check before launch."""
    f = by_family(contrib)
    top = np.argsort(-f.to_numpy(), axis=1)[:, :k]
    pos = np.take_along_axis(f.to_numpy(), top, axis=1) > 0
    return pd.Series(np.array(f.columns)[top[pos]]).value_counts() / len(f)
