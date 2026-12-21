"""A thin layer over the MLflow model registry.

Three aliases carry the whole release process:

    champion   the version whose score lenders see
    challenger a version scored on every request in shadow; its answer is logged, never shown
    previous   the last champion, kept so that a rollback is one command

Promotion and rollback only move aliases. No model is rebuilt or redeployed to roll back.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

from . import config as cfg


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(cfg.TRACKING_URI)
    return MlflowClient()


def register(run_id: str, alias: str | None = None) -> int:
    c = _client()
    try:
        c.create_registered_model(cfg.MODEL_NAME)
    except Exception:
        pass
    v = c.create_model_version(cfg.MODEL_NAME, source=f"runs:/{run_id}", run_id=run_id)
    if alias:
        c.set_registered_model_alias(cfg.MODEL_NAME, alias, v.version)
    return int(v.version)


def version_of(alias: str) -> int | None:
    try:
        return int(_client().get_model_version_by_alias(cfg.MODEL_NAME, alias).version)
    except Exception:
        return None


def load(alias_or_version: str | int):
    """Load the shipped ScoreModel for an alias ("champion") or a version number."""
    c = _client()
    mv = (c.get_model_version(cfg.MODEL_NAME, str(alias_or_version)) if str(alias_or_version).isdigit()
          else c.get_model_version_by_alias(cfg.MODEL_NAME, alias_or_version))
    model = joblib.load(Path(cfg.ARTIFACT_DIR) / mv.run_id / "score_model.joblib")
    model.meta["version"] = int(mv.version)
    return model


def promote(version: int | None = None) -> dict:
    """Make `version` (default: the current challenger) the champion. The old champion becomes `previous`."""
    c = _client()
    version = version or version_of("challenger")
    if version is None:
        raise RuntimeError("nothing to promote: no challenger alias and no version given")
    old = version_of("champion")
    if old is not None:
        c.set_registered_model_alias(cfg.MODEL_NAME, "previous", old)
    c.set_registered_model_alias(cfg.MODEL_NAME, "champion", version)
    return {"champion": version, "previous": old}


def rollback() -> dict:
    """Put the previous champion back. The version rolled back from stays registered for the post-mortem."""
    c = _client()
    prev, cur = version_of("previous"), version_of("champion")
    if prev is None:
        raise RuntimeError("no previous champion to roll back to")
    c.set_registered_model_alias(cfg.MODEL_NAME, "champion", prev)
    c.set_registered_model_alias(cfg.MODEL_NAME, "previous", cur)
    return {"champion": prev, "rolled_back_from": cur}


def set_alias(alias: str, version: int) -> None:
    _client().set_registered_model_alias(cfg.MODEL_NAME, alias, version)


def status() -> dict:
    return {a: version_of(a) for a in ("champion", "challenger", "previous", "candidate")}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Move release aliases. Nothing is rebuilt or redeployed.")
    ap.add_argument("action", choices=["status", "shadow", "promote", "rollback"])
    ap.add_argument("--version", type=int, help="version for 'shadow' or 'promote' (default: candidate / challenger)")
    a = ap.parse_args()
    if a.action == "shadow":
        set_alias("challenger", a.version or version_of("candidate"))
    elif a.action == "promote":
        promote(a.version)
    elif a.action == "rollback":
        rollback()
    print(json.dumps(status()))
