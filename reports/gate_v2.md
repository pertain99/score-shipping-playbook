# Before-and-after check: version 2 against version 1

**Verdict: BLOCKED**

Reference period: 3,652 loans requested from 2026-08-01, unseen by either model.

| Check | Value | Rule | Result |
|---|---|---|---|
| rank ordering: AUC gain, 95% lower bound | -0.0041 | >= -0.005 | pass |
| calibration: expected calibration error | 0.008 | <= 0.03 | pass |
| fairness: adverse impact ratio | 0.8714 | >= 0.8 | pass |
| fairness: change in adverse impact ratio | -0.0252 | >= -0.02 | **BLOCK** |
| score bands out of order | 0.0 | <= 0 | pass |
| members whose score moves two bands or more | 0.0082 | <= 0.1 | pass |
| score distribution shift seen by lenders (PSI over bands) | 0.046 | <= 0.25 | pass |

AUC 0.774 to 0.775 (gain +0.001, 95% interval -0.004 to +0.007).
Bad rate among the safest 60%: 5.8% to 6.0%.

## Who moves

| Segment | Loans | Bad rate |
|---|---|---|
| approved by both | 2,071 | 5.7% |
| swap in | 120 | 10.8% |
| swap out | 120 | 8.3% |
| declined by both | 1,341 | 26.3% |
