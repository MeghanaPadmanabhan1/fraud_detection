# CLIP-based AI-image detector: validation (workspace e2)

**What it is.** The `clipdet_latent10k_plus` model from Cozzolino, Poggi, Corvi, Niessner and Verdoliva, *Raising the Bar of AI-generated Image Detection with CLIP* (CVPR Workshops 2024). A frozen OpenCLIP ViT-L/14 backbone (LAION CommonPool weights, MIT) with the final projection removed and a single linear layer on top (1024 to 1). The output is a log-likelihood ratio (LLR); above 0 means "synthetic". Authors' code: Apache-2.0. Not trained by us.

**How it is served.** Registered as `image_authenticity.workbench.clip_detector` (version 1) and served on the always-on Model Serving endpoint `image-authenticity-clipdet` (CPU, scale-to-zero off). Backbone weights are stored in 16-bit and cast back to 32-bit on load. The app calls it through `app/` (`models.clipdet_remote`), as an advisory hint: it can raise "needs a look" but can never produce a firm "likely fraud" on its own.

## 1. Is the port faithful?
Same 84 held-out images (52 AI-made, 32 real) that we scored earlier with the authors' own code on a laptop.

| Check | Result |
|---|---|
| Local port vs earlier laptop scores (32-bit) | max difference 0.0001, AUC 0.793 vs 0.793 |
| 16-bit storage vs earlier laptop scores | max difference 0.0073, no verdict changes |
| Live endpoint, called by the app's own client, vs laptop | 84 of 84 calls succeeded; AUC 0.794 vs 0.793; verdict changes: 0 |
| Two phone photos (MPO JPEG) differ by 0.4 to 0.7 | The app decodes with OpenCV, which rotates by the camera orientation tag; the authors' loader does not. All other 82 images differ by at most 0.007 |

Per-image scores: `clip_detector_held_out_served_vs_laptop.json`.

## 2. Held-out performance, at the authors' operating point (LLR above 0)
**Correction.** The first version of this test compared the 52 AI images with 32 real photos that were mostly scenery (29 were photos *taken with* phones, not photos *of* devices; only 3 were devices). Most of the AI images were device-damage scenes, so the comparison partly measured subject matter. Against that set the detector scored AUC 0.794 and flagged 0 of 32 real photos. Those figures flattered it.

The corrected test uses 53 real photos of phones and electronics (see `11_ai_detection_matched_real_devices.md`):
- AI images flagged: **15 of 52** (29%)
- Real photos flagged: **4 of 53**
- AUC (ranking quality, 0.5 is a coin flip): **0.66** overall, **0.56** on the 30 Gemini images, **0.80** on the 22 images from other generators

## 3. On the 66 claims the app uses
Flagged means LLR above 0. Per-claim scores: `clip_detector_gold_claims_llr.json`.

| Fraud type | Flagged |
|---|---|
| ai_edited_damage | 0 of 5 |
| ai_generated | 0 of 8 |
| copy_move | 0 of 4 |
| genuine | 0 of 14 |
| metadata_future_date | 0 of 2 |
| metadata_old_photo | 0 of 2 |
| receipt_mismatch | 1 of 5 |
| rephotograph | 2 of 4 |
| reuse_cropped | 0 of 3 |
| reuse_exact | 0 of 4 |
| reuse_recompressed | 0 of 3 |
| screenshot | 0 of 4 |
| splice | 1 of 4 |
| upscale | 4 of 4 |

- Genuine claims flagged: **0 of 14**.
- **None of the 8 AI-generated claims was flagged** (their scores ranged from -2.6 to -0.5). Those images came from Gemini image models, which this detector is weakest on (about 0.59 to 0.72 AUC on Gemini images earlier, against about 0.89 on other generators).
- The 8 claims it did flag were already flagged by the current setup, so **it changes no verdicts on this set**. The one fraud claim the current setup leaves clear (CLM-1060, AI-generated) scores -2.4, so the detector misses it too.

## 4. Speed
Through the app's client, median 1.13 s per image, 95th percentile 1.57 s (resize, network and a ViT-L/14 forward pass on CPU).

## 5. What this does and does not show
- It is a real, working, independently published detector, ported faithfully and running live in the app.
- Its value is as an extra, independent hint. On our own data it did not catch the AI-generated claims, and it should not be described as detecting AI images reliably. Research benchmarks report the same instability across generators (see the app's "Methods and research" page).
