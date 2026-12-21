"""Rule-based transaction categoriser.

Bank descriptions are free text. The rules below are ordered: the first match wins.
Keep this file small and tested, because every feature downstream depends on it and a
bank or merchant changing its descriptor will silently change feature values.
"""
from __future__ import annotations

import re

import pandas as pd

# (category, regex). Order matters.
RULES: list[tuple[str, str]] = [
    ("own_transfer", r"ONLINE TRANSFER"),
    ("platform_loan", r"COMMUNITY LOAN"),
    ("gambling", r"BETKINGS"),
    ("advance_in", r"(ADVANCEPAL|EARLYPAY|QUICKFLOAT).*CREDIT"),
    ("advance_out", r"(ADVANCEPAL|EARLYPAY|QUICKFLOAT).*DEBIT"),
    ("fee_overdraft", r"OVERDRAFT FEE"),
    ("fee_nsf", r"RETURNED ITEM"),
    ("tax_refund", r"TAX REF"),
    ("p2p", r"ZAPPAY|CASHLINK"),
    ("payroll", r"PAYROLL|DIR DEP|DIRECT DEP|BENEFIT PMT"),
    ("gig", r"PAYOUT|EARNINGS|FLEX PAY"),
    ("rent", r"RENT PMT"),
    ("utilities", r"POWER & LIGHT"),
    ("phone", r"WIRELESS"),
    ("subscription", r"SUBSCRIPTION"),
    ("bnpl", r"SPLITPAY"),
    ("emergency", r"AUTO REPAIR|URGENT CARE"),
    ("card", r"POS DEBIT"),
]
_COMPILED = [(c, re.compile(p)) for c, p in RULES]

# Counterparties that appear under more than one name. Maps the first word of a normalised
# description to one canonical name, so that a renamed lender is not counted as a new one.
ALIASES: dict[str, str] = {}

# credits that must never be counted as income
NOT_INCOME = {"own_transfer", "platform_loan", "gambling", "advance_in", "tax_refund", "p2p"}

_NOISE = re.compile(r"[#:*.]|\d+")
_SPACES = re.compile(r"\s+")


def normalise(description: pd.Series) -> pd.Series:
    """Upper-case and strip reference numbers so that the same counterparty maps to one key."""
    s = description.str.upper().str.replace(_NOISE, " ", regex=True)
    return s.str.replace(_SPACES, " ", regex=True).str.strip()


def categorise_one(norm_desc: str) -> str:
    for cat, rx in _COMPILED:
        if rx.search(norm_desc):
            return cat
    return "other"


def categorise(description: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (source_key, category) for each description.

    Categorisation runs once per distinct normalised description, not once per row.
    """
    key = normalise(description)
    uniq = pd.Series(key.unique())
    lookup = dict(zip(uniq, uniq.map(categorise_one)))
    return key, key.map(lookup)
