"""Scoring service.

    POST /score            score one request; the champion's answer is returned,
                           the challenger's answer is computed and logged but never shown
    POST /admin/reload     pick up alias changes from the registry
    POST /admin/rollback   put the previous champion back
    GET  /health

Features are built by the same `build_features` function used in training, on the same
shape of input, so there is one implementation of every input and no training/serving skew.

Run:  uvicorn shipping.serve:app --port 8080
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from cashflow.features import build_features

from . import modeling as md
from . import reasons as rs
from . import registry

SHADOW_LOG = Path("shadow_log.jsonl")
state: dict = {"champion": None, "challenger": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        reload_models()
    except Exception:           # the service still starts; /health reports that no champion is loaded
        pass
    yield


app = FastAPI(title="community-score", lifespan=lifespan)


class Txn(BaseModel):
    posted_at: str
    amount: float
    description: str
    status: str = "posted"
    account_id: str = "A-chk"


class ScoreRequest(BaseModel):
    request_id: str
    borrower_id: str
    requested_at: str
    amount: float
    term_days: int
    balance_at_pull: float
    history_days: int
    transactions: list[Txn]


def reload_models() -> dict:
    state["champion"] = registry.load("champion")
    state["challenger"] = registry.load("challenger") if registry.version_of("challenger") else None
    return versions()


def versions() -> dict:
    return {k: (m.meta["version"] if m else None) for k, m in state.items()}


def features_for(r: ScoreRequest) -> pd.DataFrame:
    req = pd.DataFrame([{"request_id": r.request_id, "borrower_id": r.borrower_id,
                         "requested_at": pd.Timestamp(r.requested_at), "amount": r.amount, "term_days": r.term_days}])
    tx = pd.DataFrame([t.model_dump() for t in r.transactions])
    if tx.empty:
        tx = pd.DataFrame(columns=["posted_at", "amount", "description", "status", "account_id"])
    tx["posted_at"] = pd.to_datetime(tx["posted_at"])
    tx["borrower_id"] = r.borrower_id
    tx["account_id"] = tx["account_id"].where(tx["account_id"].str.endswith(("-chk", "-sav")), r.borrower_id + "-chk")
    acc = pd.DataFrame([{"request_id": r.request_id, "borrower_id": r.borrower_id, "account_id": r.borrower_id + "-chk",
                         "balance_at_pull": r.balance_at_pull, "history_days": r.history_days}])
    return build_features(req, tx, acc)


@app.get("/health")
def health():
    return {"ok": state["champion"] is not None, **versions()}


@app.post("/score")
def score(r: ScoreRequest):
    champ, chall = state["champion"], state["challenger"]
    if champ is None:
        raise HTTPException(503, "no champion model loaded")
    t0 = time.perf_counter()
    X = features_for(r)
    p = float(champ.predict_proba(X)[0])
    contrib = rs.contributions(champ.booster, X, champ.features)
    reasons = rs.top_reasons(contrib.iloc[0], X.iloc[0])
    out = {"request_id": r.request_id, "score": int(md.to_score(p)), "model_version": champ.meta["version"],
           "reasons": [x["member_reason"] for x in reasons], "lender_notes": [x["lender_note"] for x in reasons]}
    shadow = None
    if chall is not None:
        try:                    # a failing challenger must never break the answer lenders see
            shadow = {"version": chall.meta["version"], "score": int(md.to_score(float(chall.predict_proba(X)[0])))}
        except Exception as e:
            shadow = {"version": chall.meta["version"], "error": str(e)}
    with SHADOW_LOG.open("a") as f:
        f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "request_id": r.request_id,
                            "champion": {"version": out["model_version"], "score": out["score"]}, "challenger": shadow,
                            "ms": round(1000 * (time.perf_counter() - t0), 1)}) + "\n")
    return out


@app.post("/admin/reload")
def reload():
    return reload_models()


@app.post("/admin/rollback")
def rollback():
    moved = registry.rollback()
    reload_models()
    return {**moved, **versions()}
