# score-shipping-playbook

How a credit score gets trained, tested, put into production, watched, and rolled back when something breaks.

The score ranks short-term loan requests and is shown to lenders on every request. Its true outcome arrives weeks after each decision, so the playbook is built around one question: **how do you know a score is wrong before the loans tell you?**

> All data is simulated by [`cashflow/simulate.py`](cashflow/simulate.py). No real customer, bank or lender data is used. Everything runs on a laptop; the AWS scripts in [`deploy/sagemaker`](deploy/sagemaker) are provided as a starting point and were not executed against an AWS account.

## The path a model takes

```mermaid
flowchart LR
    A[Data snapshot<br/>hashed] --> B[Train<br/>monotone boosting]
    B --> C[Calibrate and evaluate<br/>out of time]
    C --> D[(Registry<br/>version + model card)]
    D --> E{Before-and-after<br/>gate}
    E -- blocked --> B
    E -- may ship --> F[Shadow<br/>scored, logged, not shown]
    F --> G[Promote<br/>alias move]
    G --> H[Monitor<br/>inputs, early read, outcomes]
    H -- alert --> I[Roll back<br/>alias move]
    H -- new data --> B
```

| Step | Command | Code |
|---|---|---|
| Train and register | `python -m shipping.train --alias candidate` | [`shipping/train.py`](shipping/train.py) |
| Before-and-after check | `python -m shipping.gate --champion champion --candidate candidate` | [`shipping/gate.py`](shipping/gate.py) |
| Start shadow scoring | `python -m shipping.registry shadow` | [`shipping/registry.py`](shipping/registry.py) |
| Serve | `uvicorn shipping.serve:app` | [`shipping/serve.py`](shipping/serve.py) |
| Promote | `python -m shipping.registry promote` | |
| Roll back | `python -m shipping.registry rollback` | |
| Replay an incident | `python run_incident.py` | [`shipping/monitor.py`](shipping/monitor.py) |
| Compare update policies | `python run_retrain.py` | [`run_retrain.py`](run_retrain.py) |

## 1. Repeatable training

Each run records the hash of its training data, the list of inputs, the parameters, the code version, its metrics on a later period, and a [model card](shipping/train.py). Two runs on the same data produce identical predictions; [a test](tests/test_release_path.py) checks it.

## 2. The before-and-after check

No change to the score ships without it. It compares the candidate with the current champion **only on loans neither model was trained or calibrated on**.

| Rule | Blocks a release? |
|---|---|
| AUC gain: 95% lower bound not below -0.005 | Yes |
| Calibration error at most 0.03 | Yes |
| Adverse impact ratio at least 0.80, and not more than 0.02 below the champion | Yes |
| No score band with a higher bad rate than the band below it | Yes |
| Share of members whose score moves two bands or more, at most 10% | Warns |
| Shift in the score distribution lenders see (PSI over bands), at most 0.25 | Warns |

**Release 1, replacing the legacy score: may ship, with two warnings.** AUC 0.686 to 0.769 (gain 0.083, interval 0.065 to 0.102) on 5,724 unseen loans. Bad rate among the safest 60% falls from 8.4% to 6.1%. The warnings: 65% of members would see their score move two bands or more, because the new score uses the top of the scale far more than the old one. That is a product and communication decision, not a modelling one: either map the new score onto the old distribution, or tell lenders what a 90 now means before it changes. See [`reports/gate.md`](reports/gate.md).

**Release 2, the same model retrained on two more months: blocked.** The AUC gain is 0.001 (interval -0.004 to +0.007), so it is not shown to be better. It lowers the adverse impact ratio by 0.025, more than the 0.02 allowed. More data did not earn a release. See [`reports/gate_v2.md`](reports/gate_v2.md).

The gate also caught a bug of mine. With isotonic calibration, two nearly identical models showed a score-distribution shift (PSI) of 1.36. Isotonic output is a step function, so the 1 to 99 score took only a few distinct values and a tiny model change moved whole blocks of members across a band edge. Switching the shipped score to smooth (Platt) calibration brought the same comparison to 0.05.

## 3. Shadow, promote, roll back

The service returns the champion's score and reasons. The challenger scores the same request and its answer is written to a log, never returned. A challenger that throws an error cannot break the answer lenders see.

Promotion and rollback only move aliases in the registry (`champion`, `challenger`, `previous`). Nothing is rebuilt to roll back, and the version rolled back from is kept for the post-mortem. [Tests](tests/test_release_path.py) cover both the registry and the `/admin/rollback` endpoint.

Online features are built by the same function as training features. A test posts three requests to the service and checks that each score equals the batch score exactly. Median latency through the local service is about 120 ms per request, nearly all of it building features in pandas.

## 4. Monitoring when the outcome is weeks away

| Layer | What it watches | How soon it can speak |
|---|---|---|
| 1. Inputs and score | Share of transaction dollars the rules cannot read, input drift, missing rates, score distribution | Same week |
| 2. Early read | Share of loans not repaid within 3 days of the due date | About 2 to 4 weeks |
| 3. Matured outcome | AUC and predicted against observed bad rate, by month of request | 6 weeks or more |

### An incident, replayed

On 20 October 2026 three cash-advance apps change the text that appears on bank statements. The rules stop recognising them. Nothing errors. See [`docs/POSTMORTEM.md`](docs/POSTMORTEM.md).

![Incident timeline](docs/img/incident_timeline.png)

| Monitor | First alert | Days after the change |
|---|---|---|
| Uncategorised share of transaction dollars (0% to 4.9%) | Week of 19 October | Same week |
| Early read: late rate 1.2 times normal | Week of 16 November | 27 |
| Input drift on the affected input, PSI at least 0.10 | Week of 7 December | 48 |
| Input drift on the affected input, PSI at least 0.25 | Week of 14 December | 55 |
| Drift in the score distribution, PSI at least 0.10 | Never | |

What the replay shows:

- **The standard drift measure was the slowest alarm.** The input decays gradually as each member's 60-day window fills with unread rows, and PSI is insensitive to a count that is zero for most members. The cheapest check, how many dollars the rules could not classify, fired in the first week and needs no model and no labels.
- **The overall score distribution never moved enough to alert,** because only a quarter of members use these apps. The harm was concentrated: their scores rose 8.9 points on average, 126 of them were pushed to a score of 80 or more, and those 126 would go bad 31% of the time against 12% for members normally scored 80 or more.
- **Rolling back the model would not have helped.** Every model version reads the same broken input. What limits the damage is a fallback model that does not use the fragile inputs: AUC 0.806 during the incident, against 0.799 for the champion on broken inputs and 0.813 with inputs intact.
- **The obvious fix was wrong.** Adding the new names to the rules restored the transaction counts but counted 976 members as using more apps than they do, because one app now appeared under two names. Mapping both names to one lender restored every input exactly.

## 5. Models that update as new data arrives

[`run_retrain.py`](run_retrain.py) scores each month from June to October 2026 with four policies, each using only outcomes known on the first of that month.

![Update policies](docs/img/retrain.png)

| Policy | Mean AUC | Mean gap between observed and predicted bad rate |
|---|---|---|
| Static, trained once | 0.764 | 9.8% |
| Recalibrated monthly on matured loans | 0.767 | 8.5% |
| Recalibrated monthly on an early signal | 0.764 | 10.2% |
| Retrained monthly from scratch | 0.763 | 10.4% |

- Monthly retraining did not rank better than a model trained once. Recalibration was the cheapest policy and the only one that helped at all.
- The newest loan with a known outcome is always about five weeks old. When the economy shifted on 1 October, no policy could react in October: in October the observed bad rate was 1.22 times what the static model predicted, and between 1.12 and 1.26 times for the others.
- The limit is how long outcomes take to arrive, not how often the model is refitted. What shortens it is a faster signal and an alarm on it, which is why layer 2 above exists.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                                              # 5 tests
python -m shipping.train --alias candidate                       # version 1
python -m shipping.gate --champion legacy --candidate candidate  # exit code 0 = may ship
python -m shipping.registry promote --version 1
python -m shipping.train --train-end 2026-06-01 --valid-end 2026-08-01 --alias candidate
python -m shipping.registry shadow
python -m shipping.gate --champion champion --candidate challenger   # exit code 1 = blocked
python run_incident.py
python run_retrain.py
```

See [`docs/RUNBOOK.md`](docs/RUNBOOK.md) for who does what when an alert fires.

## On AWS

[`deploy/sagemaker/release.py`](deploy/sagemaker/release.py) maps the same three moves onto SageMaker: a shadow variant that receives a copy of every request, a blue/green promotion with a 10% canary and automatic rollback on CloudWatch alarms, and a manual rollback to a previous endpoint configuration. It was written against the boto3 API and **has not been run** against an account.

## Limits

- The registry and service run locally. A production version needs authentication on the admin endpoints, an audit log of alias moves, and a feature store or cache in place of per-request pandas.
- Thresholds in [`shipping/config.py`](shipping/config.py) are starting points. They should be set with risk, compliance and product, and revisited after each incident.
- The simulator decides how large each effect is. The order in which the monitors fire is the finding that should carry over.
