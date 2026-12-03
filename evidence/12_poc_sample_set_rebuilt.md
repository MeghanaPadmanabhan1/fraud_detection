# Proof-of-concept sample set rebuilt with phone and electronics photos

**Why.** The first proof of concept (before the workbench) used 18 photos from a Databricks flower dataset as its "authentic" images, and 15 of its 23 edited images were edits of five of those flowers. A device-claims story should test on devices. The 4 real phone photos and the 8 edited real phones were already in the set and are unchanged.

**What changed**
- **18 authentic images** (`auth_000` to `auth_017`) are now real photos of phones and electronics from Wikimedia Commons: 11 phones, a laptop, 2 tablets, a smartwatch, earbuds, an e-reader and a camera. Open licences, no detected faces, checked by eye. Titles, pages, licences and authors: `12_poc_authentic_devices_attribution.json`.
- **15 edited images** (`shallow_000` to `shallow_014`) were regenerated from the first five new photos with the original notebook's exact recipes (copy-move, splice from the next photo, local re-save at quality 45).
- **Nothing was deleted.** The old flower images are in `/Volumes/image_authenticity/raw/images/_archive_flowers/`, and the old tables are copied to `raw.sample_manifest_flowers_backup`, `results.detections_flowers_backup`, `results.scores_flowers_backup` and `results.model_eval_flowers_backup`.
- **Pipeline:** the existing job (Run Detection Pipeline 02) was re-run with its saved default settings (Llama 4 vision model, ORB copy-move, FFT spectral, and so on). It finished in about 3 minutes. `model_eval` appends, so earlier runs remain in it.

## Result: how many images the pipeline flagged (not called "likely authentic")

| Image group | Old (flowers) | New (devices) |
|---|---|---|
| Authentic (22: 18 rebuilt + 4 unchanged real phones) | 1 of 22 | 2 of 22 |
| Edited photos (23: 15 rebuilt + 8 unchanged real phones) | 10 of 23 | 16 of 23 |
| AI-generated (9, unchanged images) | 9 of 9 | 9 of 9 |

Edited images, by group:

| Group | Images | Old flagged | New flagged |
|---|---|---|---|
| rebuilt edits | 15 | 3 of 15 | 8 of 15 |
| unchanged real-phone edits | 8 | 7 of 8 | 8 of 8 |

Authentic images the pipeline did not call authentic: old [('phone_auth_03', 'needs_review', '0.48')]; new [('auth_011', 'needs_review', '0.54'), ('phone_auth_03', 'needs_review', '0.52')].

## Result: each check's average score on authentic images, and how well it separates edits (old run 2026-10-01 to new run 2026-12-03)

| Check | Mean score on authentic images | Separation (target class minus authentic; higher is better) |
|---|---|---|
| Deepfake · ELA uniformity | 0.095 to 0.013 | -0.017 to 0.065 |
| Deepfake · Learned (vision LLM) | 0.1 to 0.227 | 0.367 to 0.173 |
| Deepfake · Spectral analysis | 0.065 to 0.079 | 0.002 to -0.012 |
| Provenance · Watermark / C2PA | 0.5 to 0.5 | 0.4 to 0.4 |
| Shallowfake · Copy-move | 0.103 to 0.194 | 0.133 to 0.095 |
| Shallowfake · ELA heatmap | 0.246 to 0.701 | 0.064 to -0.065 |
| Shallowfake · JPEG ghost | 0.205 to 0.204 | 0.0 to 0.003 |
| Shallowfake · Noise / splice | 0.302 to 0.648 | 0.126 to 0.119 |

## What this shows

- **Edits are easier to flag on device photos than on flowers:** 8 of the 15 rebuilt edits were flagged, against 3 of 15 for the flowers. The earlier note in `POC_SUMMARY.md` (phones 7 of 8 flagged, flowers 3 of 15) holds.
- **The pixel checks look worse on real device photos, not better.** The ELA hotspot check's average score on authentic images rose from 0.25 to 0.70, and the noise check's from 0.30 to 0.65, so both fire on genuine photos. ELA's separation went from 0.06 to -0.07: edited images scored slightly lower than genuine ones. This matches the workbench finding that these checks are weak signals that also fire on honest photos.
- **The vision model rated real device photos as more suspicious** (mean 0.10 to 0.23), so its separation fell from 0.37 to 0.17.
- **Authentic false alarms are about the same:** one image flagged before, two now. The new one is `auth_011`, the laptop standing on a stack of books (needs review, score 0.54).

## Caveats

- **Two things changed at once.** The old flower photos were at most 500 pixels across. The new device photos are 1,280 to 1,600 pixels. Higher resolution gives the pixel checks far more edges and detail to react to, so part of the change comes from resolution and not only from the subject. This test cannot separate the two.
- **The vision model is not repeatable.** On unchanged images its scores moved between runs: the mean learned-model score on the same 9 AI images went from 0.467 to 0.400, and on the unchanged real-phone images scores moved by up to 0.08, which flipped one verdict (`phone_shallow_02_local_recompress` went from likely authentic to needs review). Differences of a few points between runs are noise.
- **Small set:** 54 images. Each image moves a rate by about 2 points.

Unchanged-image score movement (same pixels, two runs):

| Image | Old verdict and score | New verdict and score |
|---|---|---|
| phone_auth_01 | likely_authentic 0.169 | likely_authentic 0.211 |
| phone_auth_02 | likely_authentic 0.355 | likely_authentic 0.397 |
| phone_auth_03 | needs_review 0.481 | needs_review 0.523 |
| phone_shallow_00_copy_move | needs_review 0.536 | needs_review 0.578 |
| phone_shallow_02_local_recompress | likely_authentic 0.382 | needs_review 0.466 |
| phone_shallow_07_splice | needs_review 0.61 | needs_review 0.568 |
