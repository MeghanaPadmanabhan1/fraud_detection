"""Rebuild the proof-of-concept sample set's authentic and edited images from real phone and electronics photos.

Downloads the 18 Wikimedia Commons photos listed in evidence/12_poc_authentic_devices_attribution.json (long side 1600 px,
re-saved as JPEG quality 92), writes them as auth_000..auth_017, then regenerates the 15 edited images (shallow_000..014) from
the first five using the exact copy-move / splice / local-recompress recipes of notebooks/01_generate_samples.py.
Upload the two output folders to /Volumes/<catalog>/raw/images/authentic and /shallow_fake, then re-run notebooks/02_run_pipeline.py.

    python build/poc_rebuild_authentic_devices.py <attribution.json> <out_dir>
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

ATTR, OUT = sys.argv[1], sys.argv[2]
UA = {"User-Agent": "FraudWorkbenchPOC/1.0 (Databricks field-eng demo)"}
for d in ("authentic", "shallow_fake"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)


def get(url):
    for a in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except Exception:
            time.sleep(8 * (a + 1))
    raise RuntimeError("download failed: " + url)


imgs = []
for r in json.load(open(ATTR)):
    q = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        dict(action="query", titles=r["title"], prop="imageinfo", iiprop="url", iiurlwidth="1600", format="json"))
    ii = next(iter(json.loads(get(q))["query"]["pages"].values()))["imageinfo"][0]
    im = cv2.imdecode(np.frombuffer(get(ii.get("thumburl") or ii["url"]), np.uint8), cv2.IMREAD_COLOR)
    f = 1600 / max(im.shape[:2])
    if f < 1:
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "authentic", r["image_id"] + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    imgs.append(cv2.imread(os.path.join(OUT, "authentic", r["image_id"] + ".jpg")))
    time.sleep(1.0)


def _jpg(img, q=92):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def _decode(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def edit_copy_move(img):
    out = img.copy(); h, w = out.shape[:2]; s = min(h, w) // 5; y0, x0 = h // 4, w // 4
    patch = out[y0:y0 + s, x0:x0 + s].copy(); y1, x1 = h - y0 - s, w - x0 - s
    out[y1:y1 + s, x1:x1 + s] = patch
    return out, "copy_move"


def edit_splice(img, donor):
    out = img.copy(); h, w = out.shape[:2]; s = min(h, w) // 4; dh, dw = donor.shape[:2]
    out[h // 3:h // 3 + s, w // 3:w // 3 + s] = cv2.resize(donor[:dh // 2, :dw // 2], (s, s))
    return out, "splice"


def edit_local_recompress(img):
    out = img.copy(); h, w = out.shape[:2]; s = min(h, w) // 3; y0, x0 = h // 2 - s // 2, w // 2 - s // 2
    out[y0:y0 + s, x0:x0 + s] = _decode(_jpg(out[y0:y0 + s, x0:x0 + s], q=45))
    return out, "local_recompress"


k = 0
for i, img in enumerate(imgs):
    donor = imgs[(i + 1) % len(imgs)]
    for editor, args in [(edit_copy_move, (img,)), (edit_splice, (img, donor)), (edit_local_recompress, (img,))]:
        if k >= 15:
            break
        edited, tactic = editor(*args)
        open(os.path.join(OUT, "shallow_fake", f"shallow_{k:03d}_{tactic}.jpg"), "wb").write(_jpg(edited, q=90))
        k += 1
print(f"wrote {len(imgs)} authentic and {k} edited images to {OUT}")
