"""Release steps on Amazon SageMaker: shadow test, canary promotion with automatic rollback, manual rollback.

NOT EXECUTED in this repository: no AWS account is used here. The calls follow the boto3
SageMaker client API and need an account, an execution role, a container image and CloudWatch
alarms to exist first. Read before running.

    python release.py shadow   --endpoint community-score --champion-model score-v3 --challenger-model score-v4
    python release.py promote  --endpoint community-score --champion-model score-v4 --alarms score-5xx score-p95-latency
    python release.py rollback --endpoint community-score --config community-score-v3-config
"""
import argparse
import time

import boto3

sm = boto3.client("sagemaker")
INSTANCE = "ml.c6i.large"


def _variant(name, model, weight=1.0):
    return {"VariantName": name, "ModelName": model, "InstanceType": INSTANCE, "InitialInstanceCount": 2,
            "InitialVariantWeight": weight}


def shadow(endpoint, champion_model, challenger_model, capture_s3):
    """The challenger receives a copy of every request. Its responses are captured, never returned to the caller."""
    config = f"{endpoint}-shadow-{int(time.time())}"
    sm.create_endpoint_config(
        EndpointConfigName=config,
        ProductionVariants=[_variant("champion", champion_model)],
        ShadowProductionVariants=[_variant("challenger", challenger_model)],
        DataCaptureConfig={"EnableCapture": True, "InitialSamplingPercentage": 100, "DestinationS3Uri": capture_s3,
                           "CaptureOptions": [{"CaptureMode": "Input"}, {"CaptureMode": "Output"}]},
    )
    sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=config)
    return config


def promote(endpoint, champion_model, alarms):
    """Blue/green with a 10% canary. If any alarm fires during the bake time, SageMaker rolls back by itself."""
    config = f"{endpoint}-{champion_model}-config"
    sm.create_endpoint_config(EndpointConfigName=config, ProductionVariants=[_variant("champion", champion_model)])
    sm.update_endpoint(
        EndpointName=endpoint, EndpointConfigName=config,
        DeploymentConfig={
            "BlueGreenUpdatePolicy": {
                "TrafficRoutingConfiguration": {"Type": "CANARY", "CanarySize": {"Type": "CAPACITY_PERCENT", "Value": 10},
                                                "WaitIntervalInSeconds": 900},
                "TerminationWaitInSeconds": 3600,      # keep the old fleet warm for an hour: rollback is a traffic switch
                "MaximumExecutionTimeoutInSeconds": 7200,
            },
            "AutoRollbackConfiguration": {"Alarms": [{"AlarmName": a} for a in alarms]},
        },
    )
    return config


def rollback(endpoint, config):
    """Point the endpoint back at a previous, known-good endpoint configuration."""
    sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=config)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["shadow", "promote", "rollback"])
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--champion-model")
    ap.add_argument("--challenger-model")
    ap.add_argument("--capture-s3", default="s3://YOUR-BUCKET/score-capture/")
    ap.add_argument("--alarms", nargs="*", default=[])
    ap.add_argument("--config")
    a = ap.parse_args()
    if a.action == "shadow":
        print(shadow(a.endpoint, a.champion_model, a.challenger_model, a.capture_s3))
    elif a.action == "promote":
        print(promote(a.endpoint, a.champion_model, a.alarms))
    else:
        rollback(a.endpoint, a.config)
