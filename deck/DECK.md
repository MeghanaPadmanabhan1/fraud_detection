# Stop paying fake device claims: catch them from the photo and the receipt

*Fraud Defence Workbench · insurance_firm device-protection claims · all figures from a synthetic test set of 66 claims*

---

## 1. The outcome

**Of 52 fraudulent test claims, 51 were flagged for a person, and 43 were firm "likely fraud" calls with no genuine claim among them.**
Every call comes with a plain-English reason and the evidence behind it, and a person makes the final decision.

| What the buyer cares about | Measured on the test set |
|---|---|
| Fraud caught | **51 of 52** flagged (98%); **43 of 52** firm calls (83%) |
| Money at stake flagged | **$33,919 of $34,618** of fraudulent claim value (98%) |
| Wrongly accused genuine customers | **0 of 14** received a firm "likely fraud" call |
| Genuine claims sent to a person | 6 of 14 (43%), all as "needs a human look", never as fraud |
| Explainability | every decision lists the checks that fired, in plain words |

*The 43% is the cost to manage, and it is the number we would work down first (slide 6).*

---

## 2. The problem

Customers file device-protection claims with a photo of the damage and a receipt. Fraud now arrives in three forms:

- **Reused photo** (shallowfake): a real picture, but taken from another claim, cropped, screenshotted or forwarded.
- **Generated or edited photo** (deepfake): an AI-made image, or damage painted onto a real phone.
- **Receipt that does not support the claim**: wrong amount, date or item.

A person looking at a photo cannot reliably tell these apart, and they cannot compare against thousands of earlier claims.

---

## 3. What each stakeholder gets

**Executive sponsor**
- Fewer fraudulent payouts, with the savings measurable per fraud type.
- A control that is explainable: every decision lists the checks that fired. Nothing is auto-denied.
- A clear dial between catching more fraud and bothering more genuine customers.

**Domain owner (claims investigations)**
- A ranked review queue: strongest cases first, with value at stake.
- Plain reasons ("This photo appears in an earlier claim") instead of scores.
- Their decisions are saved and feed the next round of tuning.
- Ask questions in plain English: "Which fraud types do we catch least often?"

---

## 4. The end-to-end data journey (all on Databricks)

```
 Inputs            Lakeflow pipeline           Serving                 App
 claim feed   -->  bronze (Auto Loader)  -->   Lakebase (Postgres) -->  inspect a claim
 photos            silver (quality rules)      Genie space              business view
 receipts          gold (decisions, queue)     SQL warehouse            ask the data
   |                    ^                                                review and audit
   v                    | verdicts joined in gold                           :
 Detection engine: 5 checks, rules decide, SSCD copy detection,        :  live calls
 vision models for scene and receipt ------------------------------------'
 Unity Catalog governs all of it: tables, volume, model, tags, grants
```

Picture: `deck/architecture.svg`. Text version and component table: `deck/ARCHITECTURE.md`.


| Stage | What runs | Where to look |
|---|---|---|
| **Lakeflow** ingest | Auto Loader reads raw claim files and photos into bronze, then silver (with quality rules), then gold | `pipeline/claims_pipeline.sql`, `evidence/01_*`, `evidence/02_*` |
| **Unity Catalog** governance | One catalog for tables, a volume and the SSCD model; tags mark personal data; least-privilege grants | `uc/governance.sql`, `evidence/06_*` |
| **Lakebase** serving | The review queue is synced into Postgres; reviewer decisions and the audit log are written there in milliseconds | `lakebase/setup_lakebase.py`, `evidence/04_*` |
| **ML and Gen AI** | SSCD copy detection on Model Serving; vision models read the scene and the receipt; a rules engine decides; an explainer words it | `image_authenticity/workbench/`, `ML_EXPERIMENT.md` |
| **Genie** | A space over the gold tables answers business questions with the SQL shown | `genie/`, `evidence/03_*` |
| **Databricks app** | Claim inspector, photo upload, business view, ask-the-data, compare methods, admin | `app/`, `evidence/05_*` |

---

## 5. How we know it works

- **Held-out tests with thresholds frozen first.** Nothing was tuned on the second test set.
- **Reuse detection (80 altered copies, 40 photos never seen before):**

| Method | Found | False hits |
|---|---|---|
| Quick fingerprint (pHash) | 34% | 0 of 40 |
| Feature matching (ORB) | 79 of 80 | 3 of 40 |
| **SSCD (learned)** | **80 of 80** | **0 of 40** |

- **AI-image detectors: one is in the app as an advisory hint, one was left out.** The CLIP-based detector (Cozzolino et al., CVPRW 2024) scored 0.66 AUC on 52 AI images against 53 real photos of phones and electronics (0.56 on the Gemini images), flagged 15 of the 52 and 4 of the 53 real photos, and runs on its own endpoint. An earlier test against mostly scenery had read 0.79, which flattered it. On our 66 claims it flags no genuine claim, and none of the 8 AI-generated ones, so it changes no verdicts there. SPAI (CVPR 2025) was left out: on the earlier test it scored 0.55 to 0.73, flagged 28 to 31% of real photos and took 4.5 s per image on a laptop CPU. Image shape alone separated the Gemini images at 0.96, and file bytes per pixel alone scored 0.86, more than any detector, which is why we distrust any single score.
- **The build itself was tested before release:** 29 automated checks on the shipped code and the live workspace (clean merge, data and deck numbers agree, the new code fails soft, Genie and pages work). Result: `evidence/07_pre_merge_tests.txt`. One real problem was found and fixed: the SSCD endpoint had silently reverted to scale-to-zero.
- **A learned combiner did not beat the rules.** On a fraud type held out of training its recall fell from 97% to 87%, so the explainable rules stay.

---

## 6. Honest limits, and what we would do next

- **Small and synthetic.** 66 claims built from public photos and made-up records. Treat these as direction, not guarantees.
- **False alarms are the main cost.** The weak editing checks fire on forwarded photos. Work to do: tune them on real investigator labels, and route only strong evidence to investigators.
- **AI-made photos are the weak area** (7 of 8 AI-generated claims flagged), and new generators keep arriving.
- **The decision weights are hand-set starting values, not fitted.** Tested with 5,000 random weightings: fraud claims flagged stayed at 51 of 52, and firm calls ranged from 38 to 46 (43 in the default setup). They would be set from investigator decisions in the pilot.
- **The heat map is a guide, not proof.** It always highlights the busiest parts of a photo, even a genuine one, so it never decides a claim.
- **Lakebase from the app is sub-second, not instant.** A reviewer's decision lands in Delta and in Lakebase (seen live: a decision stored in Postgres, 457 ms round trip, because each write opens a fresh secure connection).
- **Not checked yet:** photos copied from the internet. Today reuse is checked against earlier claims only.

---

## 7. Illustrative economics (assumptions, not measurements)

Per 1,000 claims, assuming **3% are fraudulent** (30 claims), average fraudulent claim **$666** (the test-set average), and **$20** of analyst time per manual look. Detection rates are the measured ones above.

| | Firm calls only | Firm calls plus "needs a human look" |
|---|---|---|
| Fraud claims caught | ~25 (83%) | ~29 (98%) |
| Fraud value stopped | ~$16,500 | ~$19,600 |
| Genuine claims sent to a person | ~0 (0 of 14 in test) | ~420 (43% in test) |
| Review cost | ~$500 | ~$8,900 |

Reading it: the firm-call route pays for itself on its own. The wider route catches about five more fraud claims per 1,000 but costs far more to review, so it only makes sense once the weak checks are tuned. **Replace these assumptions with real figures** (fraud rate, average payout, review cost) **before presenting externally.**

---

## 8. The ask

1. Approve a pilot on a slice of real claims, with investigators labelling outcomes in the app.
2. Name the fraud rate and review-cost figures so the economics can be replaced with real numbers.
3. Decide the risk appetite: firm calls only, or firm calls plus the human-look queue.

---

## Appendix: where the proof is

| Claim | Evidence (text, in the repo) |
|---|---|
| Pipeline ran and produced the gold tables | `evidence/01_lakeflow_pipeline_output.md`, `evidence/02_lakeflow_event_log.txt` |
| Genie answers business questions | `evidence/03_genie_answers.md` |
| Lakebase works and the queue is synced | `evidence/04_lakebase_smoke_test.json` |
| App pages work on real data | `evidence/05_app_page_tests.txt` |
| Governance applied | `evidence/06_unity_catalog_governance.md` |
| Build tested before release | `evidence/07_pre_merge_tests.txt` |
| Detection experiments | `ML_EXPERIMENT.md` |
