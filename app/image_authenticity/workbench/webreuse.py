"""Reverse image lookup on the open web: has this photo already been published somewhere?

Two providers, chosen by the customer in Stage 2:
  tineye      TinEye commercial API.   Key: environment variable TINEYE_API_KEY
  google_web  Google Cloud Vision Web Detection.   Key: environment variable GOOGLE_VISION_API_KEY

Nothing is sent anywhere unless the customer both selects the option AND sets its key. With no key the check
returns a plain "not configured" result and makes no network call. Keys are read from the environment only
(in a Databricks App, bind them to a secret with `valueFrom` in app.yaml); they are never logged or stored.

Sending claim photos to a third party needs the customer's own privacy review before a key is set.
"""
from __future__ import annotations

import base64
import os

import requests

PROVIDERS = {
    "tineye": {"label": "TinEye", "env": "TINEYE_API_KEY"},
    "google_web": {"label": "Google Cloud Vision Web Detection", "env": "GOOGLE_VISION_API_KEY"},
}
TINEYE_URL = "https://api.tineye.com/rest/search/"
GOOGLE_URL = "https://vision.googleapis.com/v1/images:annotate"
MAX_MATCHES = 10


def key_for(provider: str) -> str:
    return (os.environ.get(PROVIDERS[provider]["env"]) or "").strip()


def configured(provider: str) -> bool:
    return provider in PROVIDERS and bool(key_for(provider))


def parse_tineye(payload: dict) -> list:
    """TinEye search response -> [{url, page, kind, score, crawled}] (field names from the pytineye client)."""
    out = []
    for m in (payload.get("results") or {}).get("matches") or []:
        for b in (m.get("backlinks") or [])[:1] or [{}]:
            out.append({"url": m.get("image_url"), "page": b.get("backlink") or b.get("url"),
                        "kind": "match", "score": m.get("score"), "crawled": b.get("crawl_date")})
    return out[:MAX_MATCHES]


def parse_google(payload: dict) -> list:
    """Cloud Vision images:annotate WEB_DETECTION response -> same shape. Full matches rank above partial."""
    resp = (payload.get("responses") or [{}])[0]
    if resp.get("error"):
        raise RuntimeError(resp["error"].get("message", "Vision API error"))
    wd = resp.get("webDetection") or {}
    pages = [p.get("url") for p in wd.get("pagesWithMatchingImages") or []]
    out = []
    for i, m in enumerate(wd.get("fullMatchingImages") or []):
        out.append({"url": m.get("url"), "page": pages[i] if i < len(pages) else None, "kind": "full", "score": None, "crawled": None})
    for m in wd.get("partialMatchingImages") or []:
        out.append({"url": m.get("url"), "page": None, "kind": "partial", "score": None, "crawled": None})
    if not out:
        out = [{"url": None, "page": p, "kind": "page", "score": None, "crawled": None} for p in pages]
    return out[:MAX_MATCHES]


def search(provider: str, image_bytes: bytes, timeout: float = 12.0) -> dict:
    """-> {"provider", "configured": bool, "ok": bool, "matches": [...], "error": str|None}.
    The timeout stays well under the customer's 30-second API gateway limit."""
    res = {"provider": provider, "configured": configured(provider), "ok": False, "matches": [], "error": None}
    if provider not in PROVIDERS:
        res["error"] = f"unknown provider {provider!r}"
        return res
    if not res["configured"]:
        res["error"] = f"no {PROVIDERS[provider]['env']} set"
        return res
    key = key_for(provider)
    try:
        if provider == "tineye":
            r = requests.post(TINEYE_URL, headers={"x-api-key": key}, files={"image_upload": ("image.jpg", image_bytes)},
                              data={"limit": MAX_MATCHES, "sort": "score", "order": "desc"}, timeout=timeout)
            r.raise_for_status()
            res["matches"] = parse_tineye(r.json())
        else:
            body = {"requests": [{"image": {"content": base64.b64encode(image_bytes).decode()},
                                  "features": [{"type": "WEB_DETECTION", "maxResults": MAX_MATCHES}]}]}
            r = requests.post(GOOGLE_URL, headers={"x-goog-api-key": key}, json=body, timeout=timeout)
            r.raise_for_status()
            res["matches"] = parse_google(r.json())
        res["ok"] = True
    except Exception as e:  # noqa: BLE001 - never let a lookup failure break a claim; never echo the key
        res["error"] = type(e).__name__ + (f" (HTTP {e.response.status_code})" if getattr(e, "response", None) is not None else "")
    return res
