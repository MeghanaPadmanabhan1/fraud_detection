"""Tests for the web reverse-lookup option (no network, no keys): parsing, the not-configured path, and the engine finding.

    python -I build/test_web_reuse.py <repo-root>/app
"""
import os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from image_authenticity.workbench import webreuse
from image_authenticity.workbench.engine import _s2_web, EngineContext
from image_authenticity.workbench import checks

fails = []
def ok(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c: fails.append(m)

# parsing (shapes taken from the pytineye client and the Cloud Vision API reference)
t = webreuse.parse_tineye({"results": {"matches": [{"image_url": "https://a/x.jpg", "score": 98.1,
        "backlinks": [{"url": "https://a/x.jpg", "backlink": "https://a/page", "crawl_date": "2024-01-02"}]}]}, "stats": {}})
ok(len(t) == 1 and t[0]["page"] == "https://a/page" and t[0]["score"] == 98.1, "TinEye response parsed")
ok(webreuse.parse_tineye({"results": {"matches": []}}) == [], "TinEye empty result parsed")
g = webreuse.parse_google({"responses": [{"webDetection": {"fullMatchingImages": [{"url": "https://b/1.jpg"}],
        "partialMatchingImages": [{"url": "https://b/2.jpg"}], "pagesWithMatchingImages": [{"url": "https://b/p"}]}}]})
ok([m["kind"] for m in g] == ["full", "partial"] and g[0]["page"] == "https://b/p", "Google response parsed, full match first")
ok(webreuse.parse_google({"responses": [{}]}) == [], "Google empty result parsed")
try:
    webreuse.parse_google({"responses": [{"error": {"message": "quota"}}]}); ok(False, "Google error raised")
except RuntimeError:
    ok(True, "Google API error raised")

# no key -> no network call, clear message
for k in ("TINEYE_API_KEY", "GOOGLE_VISION_API_KEY"): os.environ.pop(k, None)
for p in ("tineye", "google_web"):
    r = webreuse.search(p, b"x")
    ok(r["configured"] is False and r["ok"] is False and "no " in r["error"], f"{p}: no key -> not configured, no call")
ok(webreuse.search("nope", b"x")["error"].startswith("unknown"), "unknown provider rejected")

# engine finding for each case, with the lookup stubbed
ctx = lambda res: EngineContext(index=checks.ReuseIndex(), web=lambda prov, raw: res)
base = {"provider": "tineye", "configured": True, "ok": True, "matches": [], "error": None}
f = _s2_web({}, ctx(dict(base, configured=False, ok=False)), "tineye", "TinEye", b"")[0][0]
ok(f.severity == "info" and f.evidence.get("not_configured"), "engine: no key -> info, flagged not_configured")
f = _s2_web({}, ctx(dict(base, ok=False, error="Timeout")), "tineye", "TinEye", b"")[0][0]
ok(f.severity == "info" and "Timeout" in f.text, "engine: provider error -> info, no verdict")
f = _s2_web({}, ctx(base), "tineye", "TinEye", b"")[0][0]
ok(f.severity == "green", "engine: no web match -> green")
f = _s2_web({}, ctx(dict(base, matches=[{"url": "u", "page": "https://a/page", "kind": "match", "score": 99, "crawled": None}])), "tineye", "TinEye", b"")[0][0]
ok(f.severity == "amber" and f.score == 0.7 and "https://a/page" in f.text, "engine: web match -> amber (advisory, never red)")
print("\n%d failed" % len(fails)); sys.exit(1 if fails else 0)
