"""Tests for photo triage and the stop-early gate (no network). Uses the real claim photos plus blurred / tiny / dark copies.

    python -I build/test_photo_triage.py <repo>/app <folder-of-claim-images> <claims.parquet>
"""
import sys, os, copy
sys.path.insert(0, sys.argv[1])
import cv2, numpy as np, pandas as pd
from image_authenticity.workbench import run_claim, checks
from image_authenticity.workbench.catalog import preset_config
from image_authenticity.workbench.engine import EngineContext

IMG, CL = sys.argv[2], pd.read_parquet(sys.argv[3]).set_index("claim_id")
fails = []
def ok(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c: fails.append(m)

def claim(cid):
    c = CL.loc[cid].to_dict(); c["claim_id"] = cid; c["claim_date"] = str(c["claim_date"]); c["incident_date"] = str(c["incident_date"]); return c
def enc(img): return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
def load(cid): return cv2.imread(os.path.join(IMG, os.path.basename(CL.loc[cid, "image_path"])))
def cfg(tech, gate, **p):
    c = preset_config("Production"); c["s0"]["tech"] = tech; c["s0"]["params"]["gate"] = gate; c["s0"]["params"].update(p)
    c["s4"]["enabled"] = False; c["s5"]["enabled"] = False; return c
ctx = lambda t=None: EngineContext(index=checks.ReuseIndex(), triage=t)
def ran(r): return [s.sid for s in r.stages if s.sid in ("s1", "s2", "s3") and s.status == "ran"]

# 1. every one of the 66 claim photos passes quality triage (no false stops), and results are unchanged by it
stopped = [cid for cid in CL.index if run_claim(claim(cid), enc(load(cid)), None, cfg("triage_quality", True), ctx()).route.startswith("Ask the claimant")]
ok(stopped == [], f"all 66 claim photos pass quality triage with stop-early on (stopped: {stopped})")

cid = "CLM-1007"; c = claim(cid); img = load(cid)
base = run_claim(c, enc(img), None, cfg("native_upload", False), ctx())
ok(base.stage("s0").findings[0].severity == "info", "default (native upload) is unchanged")

# 2. a blurred photo is stopped, with the right route and later stages skipped
blur = cv2.GaussianBlur(img, (0, 0), 9)
r = run_claim(c, enc(blur), None, cfg("triage_quality", True), ctx())
ok(r.route.startswith("Ask the claimant") and r.verdict == "needs_review", f"blurred photo -> {r.verdict} / {r.route}")
ok(ran(r) == [], "blurred photo: stages 1-3 did not run")
r2 = run_claim(c, enc(blur), None, cfg("triage_quality", False), ctx())
ok(ran(r2) == ["s1", "s2", "s3"] and any(f.severity == "amber" for f in r2.stage("s0").findings), "stop-early OFF: blur is flagged but the other stages still run")

# 3. tiny and dark photos
tiny = cv2.resize(img, (200, 150))
ok(run_claim(c, enc(tiny), None, cfg("triage_quality", True), ctx()).route.startswith("Ask the claimant"), "tiny photo stopped")
dark = (img * 0.03).astype("uint8")
ok(run_claim(c, enc(dark), None, cfg("triage_quality", True), ctx()).route.startswith("Ask the claimant"), "very dark photo stopped")

# 4. object type and background through the stubbed vision call
good = lambda cid_, ep, im: {"object_type": "a laptop", "matches_claim": True, "background_suspicious": 0.1, "background_note": "a desk"}
wrong = lambda cid_, ep, im: {"object_type": "a television", "matches_claim": False, "background_suspicious": 0.1, "background_note": "a living room"}
odd = lambda cid_, ep, im: {"object_type": "a laptop", "matches_claim": True, "background_suspicious": 0.9, "background_note": "studio backdrop and watermark"}
down = lambda cid_, ep, im: {"error": "timeout"}
r = run_claim(c, enc(img), None, cfg("triage_full", True), ctx(good)); ok(not any(f.stage == "s0" and f.severity in ("amber", "red") for f in r.reasons) and len(ran(r)) == 3, "right object, ordinary background: triage raises nothing, all stages run")
r = run_claim(c, enc(img), None, cfg("triage_full", True), ctx(wrong))
ok(r.route.startswith("Analyst review (checks stopped") and ran(r) == [], "wrong object: stopped, goes to an analyst")
r = run_claim(c, enc(img), None, cfg("triage_full", True), ctx(odd))
ok(any("background" in f.check and f.severity == "amber" for f in r.stage("s0").findings) and len(ran(r)) == 3, "odd background: amber hint only, does not stop the checks")
r = run_claim(c, enc(img), None, cfg("triage_full", True), ctx(down))
ok(len(ran(r)) == 3 and any(f.evidence.get("unavailable") for f in r.stage("s0").findings), "vision model down: noted, nothing stopped")
print("\n%d failed" % len(fails)); sys.exit(1 if fails else 0)
