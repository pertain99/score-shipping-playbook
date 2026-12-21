"""The repeatable training path: data snapshot -> features -> fit -> calibrate -> evaluate -> log -> register.

Run:  python -m shipping.train --train-end 2026-04-01 --alias candidate

Everything needed to reproduce the model is recorded with the run: the hash of the training
data, the exact inputs, the parameters, the code version, the metrics on the reference period,
and a model card.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from cashflow import metrics as M

from . import config as cfg
from . import modeling as md
from .data import load
from .modeling import ScoreModel


def data_hash(X: pd.DataFrame, y: np.ndarray, mask: np.ndarray, cols) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(X.loc[mask, cols], index=False).to_numpy().tobytes())
    h.update(np.nan_to_num(y[mask], nan=-1).tobytes())
    return h.hexdigest()[:16]


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "uncommitted"


def train(train_end: str, valid_end: str, test_end: str, alias: str | None = "candidate", cols=md.FEATURES,
          run_name: str | None = None, P=None, register: bool = True) -> tuple[ScoreModel, dict]:
    P = P or load()
    d = P.requests["requested_at"]
    lab = P.labelled
    tr = lab & (d < train_end).to_numpy()
    va = lab & ((d >= train_end) & (d < valid_end)).to_numpy()
    te = lab & ((d >= valid_end) & (d < test_end)).to_numpy()
    booster = md.fit_gbm(P.X, P.y, tr, va, cols=cols, monotone=True)
    raw = booster.predict_proba(P.X[cols])[:, 1]
    calibrator = md.PlattCalibrator(raw[va], P.y[va])
    meta = {"train_end": train_end, "valid_end": valid_end, "test_end": test_end, "n_train": int(tr.sum()),
            "n_valid": int(va.sum()), "n_test": int(te.sum()), "data_hash": data_hash(P.X, P.y, tr, cols),
            "git_sha": git_sha(), "trees": int(booster.best_iteration_), "n_inputs": len(cols)}
    model = ScoreModel(booster, calibrator, cols, meta)
    p = model.predict_proba(P.X)
    metrics = {"auc": M.auc(P.y[te], p[te]), "ks": M.ks(P.y[te], p[te]), "ece": M.ece(P.y[te], p[te]),
               "brier": M.brier(P.y[te], p[te]), "bad_rate_at_approval": M.bad_rate_at_approval(P.y[te], p[te], cfg.APPROVAL_RATE),
               "air": M.adverse_impact_ratio(p[te] <= np.quantile(p[te], cfg.APPROVAL_RATE), P.group[te]),
               "test_bad_rate": float(P.y[te].mean())}
    if not register:
        return model, metrics

    mlflow.set_tracking_uri(cfg.TRACKING_URI)
    mlflow.set_experiment(cfg.MODEL_NAME)
    with mlflow.start_run(run_name=run_name or f"train<{train_end}") as run:
        mlflow.log_params({**meta, **{f"lgbm_{k}": v for k, v in md.GBM_PARAMS.items()}})
        mlflow.log_metrics(metrics)
        out = Path(cfg.ARTIFACT_DIR) / run.info.run_id
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out / "score_model.joblib")
        (out / "MODEL_CARD.md").write_text(model_card(meta, metrics, cols), encoding="utf-8")
        (out / "inputs.json").write_text(json.dumps(list(cols), indent=1))
        mlflow.log_artifacts(str(out))
        from . import registry
        version = registry.register(run.info.run_id, alias)
    meta["run_id"], meta["version"] = run.info.run_id, version
    return model, metrics


def model_card(meta: dict, metrics: dict, cols) -> str:
    return f"""# Model card: {cfg.MODEL_NAME}

| | |
|---|---|
| Purpose | Rank short-term loan requests by the chance they are not repaid within 30 days of the due date |
| Shown to | Lenders, on every request, as a 1 to 99 score where higher is safer |
| Not for | Setting prices, employment or housing decisions, or any use outside loan requests on this platform |
| Trained on | {meta['n_train']:,} funded loans requested before {meta['train_end']} (data hash `{meta['data_hash']}`) |
| Calibrated on | {meta['n_valid']:,} loans requested {meta['train_end']} to {meta['valid_end']} |
| Tested on | {meta['n_test']:,} loans requested {meta['valid_end']} to {meta['test_end']}, bad rate {metrics['test_bad_rate']:.1%} |
| Model | Gradient-boosted trees, {meta['trees']} trees, monotone constraints on {sum(1 for c in cols if md.MONOTONE.get(c))} of {len(cols)} inputs |
| Code version | `{meta['git_sha']}` |

## Performance on the test period

| Measure | Value |
|---|---|
| AUC | {metrics['auc']:.3f} |
| KS | {metrics['ks']:.3f} |
| Expected calibration error | {metrics['ece']:.3f} |
| Bad rate among the safest {cfg.APPROVAL_RATE:.0%} | {metrics['bad_rate_at_approval']:.1%} |
| Adverse impact ratio at {cfg.APPROVAL_RATE:.0%} approval | {metrics['air']:.2f} |

## Known limits

- Trained only on funded loans. Requests lenders did not fund have no outcome, so the score is less certain for them.
- Income inputs are weaker for members without regular pay and for bank histories under 30 days.
- Inputs depend on rules that read bank descriptions. A bank or merchant changing its wording changes input values.
- Calibration assumes the economy of the training period. Monitor predicted against observed bad rates every week.
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-end", default="2026-04-01")
    ap.add_argument("--valid-end", default="2026-06-01")
    ap.add_argument("--test-end", default="2026-10-01")
    ap.add_argument("--alias", default="candidate")
    a = ap.parse_args()
    model, metrics = train(a.train_end, a.valid_end, a.test_end, a.alias)
    print(json.dumps({"meta": model.meta, "metrics": metrics}, indent=2, default=float))
