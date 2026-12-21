"""Load (or simulate) the portfolio, build features and labels, and define the time splits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cashflow.features import build_features
from cashflow.labels import build_labels
from cashflow.simulate import SimConfig, save, simulate

AS_OF = "2026-12-15"
TRAIN_END = "2026-04-01"      # train: requests before this date
VALID_END = "2026-06-01"      # validation (early stopping, calibration): April and May
TEST_END = "2026-10-01"       # out-of-time test: June to September
#                               stress: October onward, after the simulated economy worsens


@dataclass
class Portfolio:
    requests: pd.DataFrame
    transactions: pd.DataFrame
    accounts: pd.DataFrame
    audit: pd.DataFrame
    oracle: pd.DataFrame
    X: pd.DataFrame
    y: np.ndarray                 # 1 bad, 0 good, NaN when there is no label
    group: np.ndarray
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    stress: np.ndarray

    @property
    def labelled(self) -> np.ndarray:
        return ~np.isnan(self.y)


def load(raw: str = "data/raw", n_requests: int = 30_000, seed: int = 7) -> Portfolio:
    raw_dir = Path(raw)
    if not (raw_dir / "requests.parquet").exists():
        save(simulate(SimConfig(n_requests=n_requests, seed=seed)), raw)
    t = {p.stem: pd.read_parquet(p) for p in raw_dir.glob("*.parquet")}
    req = t["requests"]
    cache = raw_dir.parent / "features.parquet"
    if cache.exists():
        X = pd.read_parquet(cache)
    else:
        X = build_features(req, t["transactions"], t["accounts"])
        X.to_parquet(cache, index=False)
    y = build_labels(req, AS_OF)["bad"].to_numpy()
    d = req["requested_at"]
    lab = ~np.isnan(y)
    group = req["borrower_id"].map(t["audit"].set_index("borrower_id")["group"]).to_numpy()
    return Portfolio(
        requests=req, transactions=t["transactions"], accounts=t["accounts"], audit=t["audit"], oracle=t["oracle"],
        X=X, y=y, group=group,
        train=lab & (d < TRAIN_END).to_numpy(),
        valid=lab & ((d >= TRAIN_END) & (d < VALID_END)).to_numpy(),
        test=lab & ((d >= VALID_END) & (d < TEST_END)).to_numpy(),
        stress=lab & (d >= TEST_END).to_numpy(),
    )
