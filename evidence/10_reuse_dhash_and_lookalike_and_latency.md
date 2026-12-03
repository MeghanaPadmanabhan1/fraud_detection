# Two reuse methods that had not been measured, receipt readers compared, and latency

All numbers below were computed from files in this repo (the held-out reuse images in `wb_data/ml_v1/reuse/`, the saved tables in `wb_data/tables/`, and the app's own `checks.py`). Raw output: `10_reuse_dhash_and_lookalike.json`.

## 1. Reuse test: dHash and the simple look-alike search
Same test as the original run: 80 altered copies (20 photos x crop, screenshot, heavy re-save, rotate and relight) and 40 altered photos that were never indexed, against an index of 88. Thresholds are the app defaults (dHash and pHash at most 10 of 64 bits; look-alike cosine at least 0.96). A positive counts only if its best match is its own source photo.

| Method | Found | Crop | Screenshot | Re-saved | Rotated and relit | False hits (of 40) | Fingerprint per query | Compare with 88 |
|---|---|---|---|---|---|---|---|---|
| pHash (check: reproduces the saved run) | 27/80 (34%) | 0% | 0% | 100% | 35% | 0 | 3.5 ms | 0.21 ms |
| dHash | 30/80 (38%) | 0% | 0% | 100% | 50% | 0 | 3.9 ms | 0.17 ms |
| Simple look-alike search | 20/80 (25%) | 0% | 0% | 100% | 0% | 0 | 3.5 ms | 0.35 ms |

For comparison, from `wb_data/ml_v1/results.md`: ORB found 79/80 (3 false hits, 147 ms per query) and SSCD found 80/80 (0 false hits).

## 2. Receipt readers, 12 receipts (5 with a planted mismatch, 7 correct)
Each reader's output was compared with the values printed on the receipt, then the app's receipt check was run on what it read. Source: `ocr_cache.parquet`, `claims.parquet`.

| Reader | Total right | Date right | Item right | Right call (flag the 5, clear the 7) | Median / 95th percentile time |
|---|---|---|---|---|---|
| Databricks ai_parse_document (default) | 12/12 | 12/12 | 12/12 | 12/12 | 6.75 s (a single recorded figure, not a spread) |
| Llama 4 Maverick | 12/12 | 12/12 | 12/12 | 12/12 | 2.6 s / 2.7 s |
| Claude Sonnet 5 | 12/12 | 12/12 | 12/12 | 12/12 | 3.7 s / 5.3 s |
| Gemini 3.1 Pro | 10/12 | 10/12 | 10/12 | 12/12 | 4.3 s / 6.3 s |

## 3. Latency
Fast-path and stage times are the recorded times from the stored runs on the 66 claims. AI-model times are the recorded API call times; the app reads stored results for these claims and calls the models live only for new uploads.

| Setup | Fast path (stages 0 to 3), median / p95 | Slow path (stages 4 to 6), median / p95 |
|---|---|---|
| Fast path only | 112 ms / 230 ms | none |
| Production (default) | 118 ms / 235 ms | 3.4 s / 11.0 s |
| Full forensic | 478 ms / 832 ms | 3.4 s / 11.0 s |
| Challenger A | 322 ms / 759 ms | 13.5 s / 17.8 s |

| Piece | Median (95th percentile) |
|---|---|
| Quick fingerprints (pHash, dHash, look-alike) | about 4 ms per claim |
| Keypoint reuse match (ORB) | 50 ms (140 ms) |
| Noise 4 ms, ELA 19 ms, upscale 28 ms, screenshot detector 27 ms, JPEG ghost 54 ms, copy-move ORB 13 ms, copy-move SIFT 36 ms | per claim |
| Vision model on a photo: Llama 4 | 3.3 s (4.5 s) |
| Vision model on a photo: GPT-5 | 4.9 s (6.6 s) |
| Vision model on a photo: Gemini 3.1 Pro | 5.3 s (9.3 s) |
| Vision model on a photo: Claude Sonnet 5 | 6.3 s (8.8 s) |
| AI-model explainer | 3.4 s (4.6 s) |
| SSCD endpoint call | 0.47 s median in the reuse test; 0.72 to 0.85 s from the app host |
| CLIP detector endpoint call | 1.1 s (1.6 s) |
| SPAI on a laptop CPU (not in the app) | 4.5 s per image; 2.2 s on re-saved images |
| Lakebase write and read-back | 14.7 ms inside the database, 457 ms from the app |

A new upload runs its checks one after another. Adding the medians for a photo-only check with the default vision model gives roughly 5 s (fast path 0.1 s, SSCD 0.8 s, vision model 3.3 s, CLIP 1.1 s), and roughly 8 s with a receipt read by Llama 4. These are sums of medians, not an end-to-end measurement.
