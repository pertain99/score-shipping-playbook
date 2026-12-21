# Before-and-after check: version 1 against legacy score

**Verdict: may ship** with 2 warning(s) to read first

Reference period: 5,724 loans requested from 2026-06-01, unseen by either model.

| Check | Value | Rule | Result |
|---|---|---|---|
| rank ordering: AUC gain, 95% lower bound | 0.0649 | >= -0.005 | pass |
| calibration: expected calibration error | 0.0157 | <= 0.03 | pass |
| fairness: adverse impact ratio | 0.8837 | >= 0.8 | pass |
| fairness: change in adverse impact ratio | 0.0062 | >= -0.02 | pass |
| score bands out of order | 0.0 | <= 0 | pass |
| members whose score moves two bands or more | 0.6527 | <= 0.1 | **warn** |
| score distribution shift seen by lenders (PSI over bands) | 2.9987 | <= 0.25 | **warn** |

AUC 0.686 to 0.769 (gain +0.083, 95% interval +0.065 to +0.102).
Bad rate among the safest 60%: 8.4% to 6.1%.

## Who moves

| Segment | Loans | Bad rate |
|---|---|---|
| approved by both | 2,604 | 5.5% |
| swap in | 830 | 7.8% |
| swap out | 830 | 17.5% |
| declined by both | 1,460 | 29.2% |
