"""Target definition.

A funded loan is BAD if it was not repaid in full within `maturity_days` of its due date.
A loan whose due date plus `maturity_days` is still in the future has no label yet:
calling it good (it has not defaulted) or bad (repaid_at is empty) are both wrong.
An unfunded request never gets a label at all.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MATURITY_DAYS = 30


def build_labels(requests: pd.DataFrame, as_of: str | pd.Timestamp, maturity_days: int = MATURITY_DAYS) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    due = requests["due_date"]
    matured = requests["funded"] & (due + pd.Timedelta(days=maturity_days) <= as_of)
    repaid_in_time = requests["repaid_at"].notna() & (requests["repaid_at"] <= due + pd.Timedelta(days=maturity_days))
    status = np.select([~requests["funded"], ~matured, repaid_in_time], ["unfunded", "immature", "good"], default="bad")
    out = pd.DataFrame({"request_id": requests["request_id"], "label_status": status})
    out["bad"] = np.where(status == "bad", 1.0, np.where(status == "good", 0.0, np.nan))
    return out
