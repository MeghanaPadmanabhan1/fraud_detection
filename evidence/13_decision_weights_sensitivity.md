# How sensitive the verdicts are to the stage weights and decision levels

Source: the stored findings of the Production setup on the 66 test claims (`findings` and `claims`). Every verdict below is recomputed with the same rule as `decide()` in `engine.py`. The baseline is checked against the stored Production results, which are 51 flagged, 43 firm calls, 6 genuine flagged, 0 firm calls on genuine). Script: `build/decision_sensitivity.py`.

## What the current numbers are

Stage weights (`STAGE_WEIGHT`): Photo details 0.9, Seen before? 0.95, Signs of editing 0.6, Made by AI? 0.75, Receipt 0.85. Decision levels: likely fraud at confidence 0.75 or any red finding; needs a human look at 0.45 or any amber finding.

**Provenance.** The repository holds no record of how these weights and the 0.75 and 0.45 levels were chosen: no comment, document or commit message explains them, and the git history starts after they were written. Treat them as hand-set starting values. What was calibrated on the genuine test photos is each pixel check's own amber and red threshold (`catalog.py`), which is a separate thing.

## Where the weights can matter at all

- 38 of 66 claims have at least one red finding. They are always "likely fraud", whatever the weights.
- 19 of 66 claims have only amber findings (13 fraud, 6 genuine). These are the only claims whose verdict can change when a weight changes: between "likely fraud" and "needs a human look".
- A claim is flagged (sent to a person) whenever any check fires, so the number flagged does not depend on the weights.

## A. All five weights set to the same value

| Setting | Fraud claims flagged (of 52) | Firm calls on fraud | Genuine claims flagged (of 14) | Firm calls on genuine |
|---|---|---|---|---|
| current weights | 51 | 43 | 6 | 0 |
| all weights = 0.0 | 51 | 38 | 6 | 0 |
| all weights = 0.3 | 51 | 38 | 6 | 0 |
| all weights = 0.5 | 51 | 39 | 6 | 0 |
| all weights = 0.75 | 51 | 42 | 6 | 0 |
| all weights = 0.9 | 51 | 46 | 6 | 2 |
| all weights = 1.0 | 51 | 46 | 6 | 2 |

## B. One stage's weight set to 0, the others unchanged

| Setting | Fraud claims flagged (of 52) | Firm calls on fraud | Genuine claims flagged (of 14) | Firm calls on genuine |
|---|---|---|---|---|
| Photo details weight = 0 | 51 | 39 | 6 | 0 |
| Seen before? weight = 0 | 51 | 43 | 6 | 0 |
| Signs of editing weight = 0 | 51 | 40 | 6 | 0 |
| Made by AI? weight = 0 | 51 | 41 | 6 | 0 |
| Receipt weight = 0 | 51 | 43 | 6 | 0 |

## C. 5,000 random weightings (each stage's weight drawn uniformly from 0.2 to 1.0, seed 0)

| Measure | Minimum | Median | Maximum |
|---|---|---|---|
| Fraud claims flagged | 51 | 51 | 51 |
| Firm calls on fraud | 38 | 42 | 46 |
| Genuine claims flagged | 6 | 6 | 6 |
| Firm calls on genuine | 0 | 0 | 2 |

In 3509 of 5,000 weightings no genuine claim got a firm call; across those, firm calls on fraud ranged from 38 to 46.

## D. The decision levels, with the current weights

| Likely-fraud level | Fraud flagged | Firm calls on fraud | Genuine flagged | Firm calls on genuine |
|---|---|---|---|---|
| 0.5 | 51 | 48 | 6 | 3 |
| 0.6 | 51 | 46 | 6 | 0 |
| 0.7 | 51 | 46 | 6 | 0 |
| 0.75 (current) | 51 | 43 | 6 | 0 |
| 0.8 | 51 | 40 | 6 | 0 |
| 0.9 | 51 | 39 | 6 | 0 |

| Review level | Fraud flagged | Genuine flagged |
|---|---|---|
| 0.0 | 52 | 14 |
| 0.2 | 51 | 6 |
| 0.45 (current) | 51 | 6 |
| 0.7 | 51 | 6 |
| 0.9 | 51 | 6 |

**The review level does nothing above zero.** Confidence is built only from findings that fired, so a claim with no fired finding has confidence 0 and a claim with one is already sent to a person. Only a level of exactly 0 changes anything (it flags every claim). The Admin page's "Review threshold" slider therefore has no effect on these results.

## What this means

- The headline result (51 of 52 flagged, 0 firm calls on genuine claims) does not depend on the weights. Only the split between firm calls and "needs a human look" does.
- The weights are not tuned to this data. Firm calls on fraud stay between 38 and 46 under any weighting tried, and the current 43 is mid-range.
- Raising every weight to about 0.9 buys three more firm calls on fraud but also gives 2 genuine claims a firm call. The 0.75 level moves results more than any single weight: at 0.6 to 0.7 there are 46 firm calls and none on genuine claims; at 0.5 three genuine claims get one.
- With 19 claims in play, fitting the weights to this data would be fitting noise. They should be set from investigators' decisions in a pilot.

Small set: 66 claims, 14 genuine, so each genuine claim moves a rate by 7 points.
