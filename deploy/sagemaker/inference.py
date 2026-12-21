"""Entry point for a SageMaker scikit-learn serving container.

The container calls model_fn once at start-up and then input_fn -> predict_fn -> output_fn per
request. The same ScoreModel object that the local service uses is loaded here, so the score is
computed by one implementation wherever it runs.

NOT EXECUTED in this repository: no AWS account is used here. Treat as a starting point.
"""
import json
import os

import joblib
import pandas as pd


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "score_model.joblib"))


def input_fn(body, content_type):
    if content_type != "application/json":
        raise ValueError(f"unsupported content type {content_type}")
    return pd.DataFrame(json.loads(body)["instances"])


def predict_fn(features, model):
    p = model.predict_proba(features)
    return {"probability_bad": p.tolist(), "score": model.score(features).tolist(), "model_version": model.meta.get("version")}


def output_fn(prediction, accept):
    return json.dumps(prediction), "application/json"
