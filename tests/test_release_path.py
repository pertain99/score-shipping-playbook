import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from shipping import registry
from shipping.gate import before_after


def test_training_is_reproducible(workspace):
    from shipping.train import train
    _, P = workspace
    a, ma = train("2026-04-01", "2026-06-01", "2026-10-01", P=P, register=False)
    b, mb = train("2026-04-01", "2026-06-01", "2026-10-01", P=P, register=False)
    assert a.meta["data_hash"] == b.meta["data_hash"]
    assert np.allclose(a.predict_proba(P.X), b.predict_proba(P.X))
    assert ma == mb


def test_promote_then_rollback_only_moves_aliases(workspace, two_versions):
    v_champ, v_chall = registry.version_of("champion"), registry.version_of("challenger")
    moved = registry.promote()
    assert moved == {"champion": v_chall, "previous": v_champ}
    back = registry.rollback()
    assert back["champion"] == v_champ and registry.version_of("champion") == v_champ
    assert registry.version_of("previous") == v_chall          # the rolled-back version is kept for the post-mortem


def test_gate_blocks_a_worse_model_and_passes_an_equal_one(workspace, two_versions):
    _, P = workspace
    same = before_after(P, "champion", "champion")
    ok = {c["check"]: c["ok"] for c in same["checks"]}
    assert same["auc"]["diff"] == 0 and ok["rank ordering: AUC gain, 95% lower bound"]
    assert ok["fairness: change in adverse impact ratio"] and not same["warnings"]
    worse = before_after(P, "champion", "legacy")              # going back to the legacy score must be blocked
    assert not worse["may_ship"]
    assert any("rank ordering" in c for c in worse["blocked_by"])


def _payload(P, i):
    r = P.requests.iloc[i]
    tx = P.transactions[P.transactions["borrower_id"] == r["borrower_id"]]
    a = P.accounts.iloc[i]
    return {"request_id": r["request_id"], "borrower_id": r["borrower_id"], "requested_at": str(r["requested_at"]),
            "amount": float(r["amount"]), "term_days": int(r["term_days"]), "balance_at_pull": float(a["balance_at_pull"]),
            "history_days": int(a["history_days"]),
            "transactions": [{"posted_at": str(t.posted_at), "amount": float(t.amount), "description": t.description,
                              "status": t.status, "account_id": t.account_id} for t in tx.itertuples()]}


def test_service_matches_batch_scores_and_logs_the_shadow(workspace, two_versions, tmp_path, monkeypatch):
    from shipping import modeling as md, serve
    _, P = workspace
    monkeypatch.setattr(serve, "SHADOW_LOG", tmp_path / "shadow.jsonl")
    serve.reload_models()
    client = TestClient(serve.app)
    champ = registry.load("champion")
    for i in (10, 500, 2500):
        got = client.post("/score", json=_payload(P, i)).json()
        want = int(md.to_score(champ.predict_proba(P.X.iloc[[i]]))[0])
        assert got["score"] == want, "online features must equal batch features"
        assert got["model_version"] == champ.meta["version"] and 1 <= len(got["reasons"]) <= 4
    log = pd.read_json(tmp_path / "shadow.jsonl", lines=True)
    assert len(log) == 3 and log["challenger"].iloc[0]["version"] == registry.version_of("challenger")


def test_rollback_endpoint_switches_the_served_version(workspace, two_versions, tmp_path, monkeypatch):
    from shipping import serve
    monkeypatch.setattr(serve, "SHADOW_LOG", tmp_path / "shadow.jsonl")
    serve.reload_models()
    client = TestClient(serve.app)
    before = client.get("/health").json()["champion"]
    registry.promote()
    assert client.post("/admin/reload").json()["champion"] != before
    assert client.post("/admin/rollback").json()["champion"] == before
