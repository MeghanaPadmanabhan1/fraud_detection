# Work host paths are used as written; set them for your machine (images, repo root, weights). Written for this analysis; see evidence/11_ai_detection_matched_real_devices.md.
"""Fetch REAL photos of phones and other electronics from Wikimedia Commons (open licences, no faces).
Resumable. Output: /tmp/clipdet/real_dev/*.jpg and index.json (page, licence, artist, category)."""
import json, os, random, re, sys, time, urllib.parse, urllib.request
import cv2, numpy as np
OUT = "/tmp/clipdet/real_dev"; os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "FraudWorkbenchPOC/1.0 (Databricks field-eng demo)"}
FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
PLAN = [("Smartphones", 26), ("Mobile phones", 18), ("Laptops", 5), ("Tablet computers", 7), ("Smartwatches", 3), ("Headphones", 3),
        ("Digital cameras", 3), ("Computer keyboards", 2), ("E-readers", 2), ("Electronic waste", 3)]
LIC = re.compile(r"^(CC BY(-SA)? [0-9.]+|CC0.*|Public domain|PD.*)$", re.I)
BAD = re.compile(r"logo|icon|diagram|svg|screenshot|render|illustration|schematic|map|chart|poster|ad\b|advert", re.I)
random.seed(11)
def get(url, binary=False):
    for a in range(7):
        try:
            d = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
            return d if binary else json.loads(d)
        except Exception as e:
            time.sleep(10 * (a + 1))
    return None
def api(**p):
    p["format"] = "json"; return get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(p))
idx_path = OUT + "/index.json"
index = json.load(open(idx_path)) if os.path.exists(idx_path) else []
have = {r["page"] for r in index}
for cat, want in PLAN:
    got = sum(1 for r in index if r["category"] == cat)
    if got >= want: continue
    r = api(action="query", list="categorymembers", cmtitle="Category:" + cat, cmtype="file", cmlimit="500")
    titles = [m["title"] for m in (r or {}).get("query", {}).get("categorymembers", []) if not BAD.search(m["title"]) and m["title"].lower().endswith((".jpg", ".jpeg"))]
    random.shuffle(titles); tried = 0
    for t in titles:
        if got >= want or tried >= want * 8: break
        tried += 1
        page = "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_"))
        if page in have: continue
        q = api(action="query", titles=t, prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth="1600")
        pg = next(iter((q or {}).get("query", {}).get("pages", {}).values()), {}); ii = (pg.get("imageinfo") or [{}])[0]
        if ii.get("mime") != "image/jpeg" or min(ii.get("width", 0), ii.get("height", 0)) < 900: continue
        em = ii.get("extmetadata", {}); lic = (em.get("LicenseShortName", {}).get("value") or "").strip()
        if not LIC.match(lic): continue
        if re.search(r"ai|generated|midjourney|dall", (em.get("Categories", {}).get("value") or ""), re.I) and "generated" in (em.get("Categories", {}).get("value") or "").lower(): continue
        data = get(ii.get("thumburl") or ii["url"], binary=True)
        if not data: continue
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if im is None or min(im.shape[:2]) < 700: continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); s = 640 / max(g.shape); small = cv2.resize(g, None, fx=s, fy=s) if s < 1 else g
        if len(FACE.detectMultiScale(small, 1.1, 5, minSize=(40, 40))) > 0: continue
        fn = f"dev_{len(index):03d}.jpg"; open(os.path.join(OUT, fn), "wb").write(data)
        artist = re.sub(r"<[^>]+>", "", em.get("Artist", {}).get("value") or "")[:80]
        index.append(dict(file=fn, page=page, title=t, licence=lic, artist=artist, category=cat, w=im.shape[1], h=im.shape[0]))
        have.add(page); got += 1; json.dump(index, open(idx_path, "w"), indent=1)
        print(f"{fn} {cat:18} {lic:12} {im.shape[1]}x{im.shape[0]} {t[:60]}", flush=True)
        time.sleep(1.2)
print("TOTAL", len(index), {c: sum(1 for r in index if r['category'] == c) for c, _ in PLAN})
