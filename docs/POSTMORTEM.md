# Post-mortem: cash-advance inputs silently decayed after a descriptor change

**Status:** simulated incident, replayed by [`run_incident.py`](../run_incident.py). Every number below comes from [`reports/incident.json`](../reports/incident.json).

## Summary

On 20 October 2026 three cash-advance apps changed the text that appears on members' bank statements. The transaction rules no longer recognised them. Nothing failed. Over the next eight weeks the inputs that count cash-advance use fell toward zero for the members who use those apps, and their scores rose by 8.9 points on average.

## Impact

- 4,484 requests were scored after the change; 1,214 came from members who use these apps.
- 126 of those members were shown to lenders with a score of 80 or more when the correct score was below 80.
- Those 126 loans would go bad 31% of the time. Members normally scored 80 or more go bad 12% of the time.
- Members who do not use the apps were not affected at all.
- Rank ordering across all requests fell from AUC 0.813 to 0.799.

## Timeline

| Day | Event |
|---|---|
| 0 (20 October) | Descriptors change. 4.9% of transaction dollars become uncategorised, from 0%. |
| 0 to 6 | The uncategorised-dollars monitor crosses its threshold. **This is the alert that should page someone.** |
| 27 | Early-read late rate reaches 1.2 times normal. Partly this incident, partly a worsening economy that began on 1 October. The two cannot be told apart from this signal alone. |
| 48 | Input drift (PSI) on the affected input reaches the warning level. |
| 55 | Input drift reaches the alert level. |
| Never | The overall score distribution does not move enough to alert. |

## Why the standard monitor was slow

The affected input looks back 60 days. On the day of the change it is almost entirely built from old, recognised rows. It decays as the window fills. And because three quarters of members have a value of zero both before and after, a distribution-level measure such as PSI barely moves until the decay is nearly complete.

## What went well

- The cheapest monitor fired first. Counting dollars the rules cannot read needs no model and no outcome.
- A fallback model without the fragile inputs was available and outperformed the broken champion (AUC 0.806 against 0.799).

## What went badly

- The first fix was wrong. Adding the new names to the rules brought the transaction counts back but counted 976 members as using more apps than they do: the same app now appeared under an old and a new name. The fix that restored every input exactly was to map both names to one lender.
- A model rollback was considered and would have done nothing. Every model version reads the same input.

## Actions

| Action | Type |
|---|---|
| Page on-call when uncategorised transaction dollars rise 3 points in a week | Monitor |
| Track each known lender, employer and biller by an identity, not by its text | Design |
| Keep a registered fallback model that excludes inputs built from free-text rules | Design |
| Add the old-and-new-name case to the feature tests | Test |
| Review the top 20 unrecognised descriptions every week | Routine |
| Re-score affected requests and report the count to compliance and legal | Follow-up |
