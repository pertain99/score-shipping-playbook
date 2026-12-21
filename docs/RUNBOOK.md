# Runbook: the score

Who does what when an alert fires. Written to be followed at 2 a.m. by someone who did not build the model.

## Roles

| Role | Can do |
|---|---|
| On-call data scientist | Read monitors, switch to the fallback model, start a rollback, open an incident |
| On-call backend engineer | Roll back the service or the registry alias, restart, check logs |
| Head of Data | Decide to pause the score, approve a promotion, sign off the post-mortem |
| Compliance and legal | Told within one working day of any incident that changed scores members or lenders saw |

Any one of the first two can roll back alone. Promotion needs two people.

## Alerts and first moves

| Alert | Likely cause | First move (within 30 minutes) |
|---|---|---|
| Uncategorised transaction dollars up 3 points | A bank, merchant or lender changed its descriptor; a new data provider format | List the top unrecognised descriptions. If they belong to a category the model uses, switch to the fallback model. |
| Input missing rate up 5 points | Upstream pipeline or provider outage | Check the provider status. If the input is in the model, switch to the fallback model. |
| Input PSI at least 0.25 | Population change, or a slow data break | Compare by acquisition channel and by bank. A break shows in one bank or one category; a population change shows across them. |
| Score distribution PSI at least 0.10 | Any of the above, or a bad deploy | Check whether a model or code release happened in the last 24 hours. If yes, roll back first and investigate second. |
| Early read: late rate 1.2 times normal for 2 weeks | Economy, a seasonal effect, or a model that has stopped ranking | Check AUC of the score against the early-read flag. If ranking holds, the level moved: recalibrate. If ranking fell, treat as a model failure. |
| Observed over predicted bad rate at least 1.2 | Calibration drift | Recalibrate on the latest matured loans, run the gate, tell lenders the level changed. |
| Service errors or latency | Infrastructure | Backend on-call. The score service must fail closed: return no score, never a stale or default one. |

## Rolling back

```bash
python -m shipping.registry status
python -m shipping.registry rollback     # moves the champion alias to the previous version
curl -X POST http://score-service/admin/reload
```

Rollback takes effect on the next request. The version rolled back from stays in the registry.

**Roll back the thing that changed.** If a model release caused the problem, roll back the model. If an input broke, rolling back the model does nothing, because every version reads the same input. Switch to the fallback model that does not use it.

## After any incident

1. Freeze: no promotions until the post-mortem is written.
2. Count who was affected: requests scored, members whose score moved, loans funded on a wrong score.
3. Tell compliance and legal, with those counts.
4. Fix, then add the failure as a test or a monitor so that it cannot be silent a second time.
5. Write the post-mortem within five working days. Blame the process, not a person.
