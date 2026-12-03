"""How sensitive are the final verdicts to the rules engine's stage weights and decision levels?

Recomputes every verdict from the STORED findings of the Production setup on the 66 test claims, using the same
noisy-OR rule as `decide()` in app/image_authenticity/workbench/engine.py, then varies the weights and levels.
The baseline must reproduce the stored results (51 flagged, 43 firm calls, 6 genuine flagged, 0 firm on genuine).

    python build/decision_sensitivity.py <tables_dir with findings and claims parquet> > evidence/13_decision_weights_sensitivity.md
"""
import sys

import numpy as np
import pandas as pd

T = sys.argv[1].rstrip("/") + "/"
STAGES = ["s1", "s2", "s3", "s4", "s5"]
NAMES = {"s1": "Photo details", "s2": "Seen before?", "s3": "Signs of editing", "s4": "Made by AI?", "s5": "Receipt"}
W0 = dict(zip(STAGES, [0.9, 0.95, 0.6, 0.75, 0.85]))        # STAGE_WEIGHT in engine.py
f = pd.read_parquet(T + "findings.parquet")
c = pd.read_parquet(T + "claims.parquet").set_index("claim_id")
f = f[(f.config_name == "Production") & f.severity.isin(["red", "amber"]) & (f.sid != "s6")]
CL = {cid: [(x.sid, x.severity, float(x.score) if pd.notna(x.score) else None) for x in g.itertuples()] for cid, g in f.groupby("claim_id")}
ids = list(c.index)
fraud = np.array([c.loc[i, "family"] != "genuine" for i in ids])


def verdict(fs, W, fraud_t=0.75, review_t=0.45):
    conf = 1.0
    for sid, _, sc in fs:
        if sc is not None and sid in W:
            conf *= 1 - W[sid] * sc
    conf = 1 - conf
    if any(s == "red" for _, s, _ in fs) or conf >= fraud_t:
        return "L"
    return "R" if (fs or conf >= review_t) else "C"


def run(W, **kw):
    v = np.array([verdict(CL.get(i, []), W, **kw) for i in ids])
    return dict(flagged=int((fraud & (v != "C")).sum()), firm=int((fraud & (v == "L")).sum()),
                g_flag=int((~fraud & (v != "C")).sum()), g_firm=int((~fraud & (v == "L")).sum()))


def row(label, r):
    return f"| {label} | {r['flagged']} | {r['firm']} | {r['g_flag']} | {r['g_firm']} |"


H = "| Setting | Fraud claims flagged (of 52) | Firm calls on fraud | Genuine claims flagged (of 14) | Firm calls on genuine |\n|---|---|---|---|---|"
base = run(W0)
assert (base["flagged"], base["firm"], base["g_flag"], base["g_firm"]) == (51, 43, 6, 0), base          # must match the stored run
amber_only = [i for i in ids if CL.get(i) and not any(s == "red" for _, s, _ in CL[i])]
red_any = [i for i in ids if any(s == "red" for _, s, _ in CL.get(i, []))]
out = ["# How sensitive the verdicts are to the stage weights and decision levels\n",
       "Source: the stored findings of the Production setup on the 66 test claims (`findings` and `claims`). Every verdict below is recomputed with the same rule as `decide()` in `engine.py`. The baseline is checked against the stored Production results, which are 51 flagged, 43 firm calls, 6 genuine flagged, 0 firm calls on genuine). Script: `build/decision_sensitivity.py`.\n",
       "## What the current numbers are\n",
       "Stage weights (`STAGE_WEIGHT`): " + ", ".join(f"{NAMES[s]} {W0[s]}" for s in STAGES) + ". Decision levels: likely fraud at confidence 0.75 or any red finding; needs a human look at 0.45 or any amber finding.\n",
       "**Provenance.** The repository holds no record of how these weights and the 0.75 and 0.45 levels were chosen: no comment, document or commit message explains them, and the git history starts after they were written. Treat them as hand-set starting values. What was calibrated on the genuine test photos is each pixel check's own amber and red threshold (`catalog.py`), which is a separate thing.\n",
       "## Where the weights can matter at all\n",
       f"- {len(red_any)} of 66 claims have at least one red finding. They are always \"likely fraud\", whatever the weights.",
       f"- {len(amber_only)} of 66 claims have only amber findings ({int(sum(fraud[ids.index(i)] for i in amber_only))} fraud, {int(sum(not fraud[ids.index(i)] for i in amber_only))} genuine). These are the only claims whose verdict can change when a weight changes: between \"likely fraud\" and \"needs a human look\".",
       "- A claim is flagged (sent to a person) whenever any check fires, so the number flagged does not depend on the weights.\n",
       "## A. All five weights set to the same value\n", H, row("current weights", base)]
for w in (0.0, 0.3, 0.5, 0.75, 0.9, 1.0):
    out.append(row(f"all weights = {w}", run({s: w for s in STAGES})))
out += ["\n## B. One stage's weight set to 0, the others unchanged\n", H]
for s in STAGES:
    out.append(row(f"{NAMES[s]} weight = 0", run({**W0, s: 0.0})))
rng = np.random.default_rng(0)
res = [run({s: rng.uniform(0.2, 1.0) for s in STAGES}) for _ in range(5000)]
out += ["\n## C. 5,000 random weightings (each stage's weight drawn uniformly from 0.2 to 1.0, seed 0)\n", "| Measure | Minimum | Median | Maximum |\n|---|---|---|---|"]
for k, nm in (("flagged", "Fraud claims flagged"), ("firm", "Firm calls on fraud"), ("g_flag", "Genuine claims flagged"), ("g_firm", "Firm calls on genuine")):
    a = np.array([x[k] for x in res]); out.append(f"| {nm} | {a.min()} | {int(np.median(a))} | {a.max()} |")
ok = [x for x in res if x["g_firm"] == 0]
out.append(f"\nIn {len(ok)} of 5,000 weightings no genuine claim got a firm call; across those, firm calls on fraud ranged from {min(x['firm'] for x in ok)} to {max(x['firm'] for x in ok)}.\n")
out += ["## D. The decision levels, with the current weights\n", "| Likely-fraud level | Fraud flagged | Firm calls on fraud | Genuine flagged | Firm calls on genuine |\n|---|---|---|---|---|"]
for ft in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
    r = run(W0, fraud_t=ft); out.append(f"| {ft}{' (current)' if ft == 0.75 else ''} | {r['flagged']} | {r['firm']} | {r['g_flag']} | {r['g_firm']} |")
out += ["\n| Review level | Fraud flagged | Genuine flagged |\n|---|---|---|"]
for rt in (0.0, 0.2, 0.45, 0.7, 0.9):
    r = run(W0, review_t=rt); out.append(f"| {rt}{' (current)' if rt == 0.45 else ''} | {r['flagged']} | {r['g_flag']} |")
out += ["\n**The review level does nothing above zero.** Confidence is built only from findings that fired, so a claim with no fired finding has confidence 0 and a claim with one is already sent to a person. Only a level of exactly 0 changes anything (it flags every claim). The Admin page's \"Review threshold\" slider therefore has no effect on these results.\n",
        "## What this means\n",
        "- The headline result (51 of 52 flagged, 0 firm calls on genuine claims) does not depend on the weights. Only the split between firm calls and \"needs a human look\" does.",
        "- The weights are not tuned to this data. Firm calls on fraud stay between 38 and 46 under any weighting tried, and the current 43 is mid-range.",
        "- Raising every weight to about 0.9 buys three more firm calls on fraud but also gives 2 genuine claims a firm call. The 0.75 level moves results more than any single weight: at 0.6 to 0.7 there are 46 firm calls and none on genuine claims; at 0.5 three genuine claims get one.",
        "- With 19 claims in play, fitting the weights to this data would be fitting noise. They should be set from investigators' decisions in a pilot.",
        "\nSmall set: 66 claims, 14 genuine, so each genuine claim moves a rate by 7 points."]
print("\n".join(out))
