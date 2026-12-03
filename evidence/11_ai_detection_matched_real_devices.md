# AI-image detection re-tested against real photos of phones and electronics

**Why this test exists.** The first held-out test compared 52 AI images with 32 real photos that were mostly scenery. Only 3 of the 32 were devices, while 30 of the AI images were device-damage scenes, so subject matter was a confound. This test uses **53 real photos of phones and electronics** from Wikimedia Commons (open licences, no detected faces, checked by eye; list with licences and authors in `11_real_device_photos_index.json`) against the same 52 AI images. Everything else is unchanged: three views of every image (as received; forwarded and re-saved, longest side 1024, JPEG 70; centre-cropped 768, JPEG 75, metadata stripped), AUC with a 1,000-resample bootstrap 95% interval, and each check at its default threshold.

**Scripts:** `build/ml_v2_fetch_device_photos.py`, `build/ml_v2_score.py`, `build/ml_v2_analyze.py`. Per-image scores: `11_matched_scores.json`. SPAI was not re-run (it is not in the app, and takes seconds per image per view).

**What changed.**
- The CLIP detector fell from 0.79 AUC to **0.66** overall and **0.56 on the Gemini images**, close to a coin flip. At its default threshold it flags 15 of 52 AI images and **4 of 53 real device photos** (it had flagged 0 of the 32 scenery photos).
- The shortcut probes now beat every detector: **file bytes per pixel alone scores 0.86** (original files), and image shape alone separates the Gemini images at **0.96**.
- The app's pixel checks are at or below chance on AI images. ELA scores 0.24 because real device photos show more error variation than AI images. ELA uniformity is the best of them (0.64 to 0.76) but flags nothing at its default threshold.
- Gemini images are where the detector fails (0.56). Against Bing, DALL-E, Firefly, Ideogram and Midjourney images it scores 0.80.

**What did not change.** The 66-claim results (51 of 52 flagged, 43 firm calls, none on a genuine claim), the reuse results, and the CLIP detector's behaviour on the 66 claims (0 of 14 genuine flagged, none of the 8 AI-generated claims flagged) are unaffected: those use matched subjects.


### ALL 52 AI vs 53 real devices

| Check | Original files | Forwarded and re-saved | Centre-cropped | Default threshold, original files: AI caught / real flagged |
|---|---|---|---|---|
| CLIP detector (in the app, advisory) | 0.66 [0.56-0.76] | 0.61 [0.50-0.71] | 0.64 [0.53-0.74] | 15 of 52 / 4 of 53 |
| ELA | 0.24 [0.15-0.33] | 0.40 [0.29-0.53] | 0.18 [0.10-0.26] | 2 of 52 / 12 of 53 |
| JPEG ghost | 0.54 [0.43-0.65] | 0.41 [0.30-0.52] | 0.35 [0.25-0.46] | 1 of 52 / 0 of 53 |
| Noise residual | 0.54 [0.42-0.64] | 0.34 [0.23-0.45] | 0.37 [0.27-0.47] | 18 of 52 / 12 of 53 |
| Copy-move ORB | 0.36 [0.27-0.45] | 0.34 [0.25-0.42] | 0.44 [0.36-0.53] | 2 of 52 / 8 of 53 |
| Copy-move SIFT | 0.24 [0.15-0.33] | 0.37 [0.27-0.47] | 0.39 [0.29-0.50] | 8 of 52 / 24 of 53 |
| Spectral FFT | 0.47 [0.36-0.58] | 0.25 [0.16-0.34] | 0.26 [0.17-0.36] | 0 of 52 / 0 of 53 |
| Spectral DCT | 0.38 [0.27-0.48] | 0.32 [0.23-0.43] | 0.29 [0.19-0.39] | 0 of 52 / 0 of 53 |
| ELA uniformity | 0.64 [0.52-0.73] | 0.76 [0.66-0.85] | 0.72 [0.61-0.82] | 0 of 52 / 0 of 53 |
| Upscale | 0.41 [0.31-0.53] | 0.37 [0.26-0.47] | 0.44 [0.34-0.55] | 4 of 52 / 3 of 53 |
| Recapture | 0.70 [0.62-0.79] | 0.49 [0.47-0.50] | 0.50 [0.50-0.50] | 0 of 52 / 2 of 53 |
| PROBE: aspect ratio only | 0.62 [0.49-0.75] | 0.62 [0.50-0.74] | 0.50 [0.50-0.50] | n/a |
| PROBE: bytes per pixel only | 0.86 [0.79-0.93] | 0.77 [0.68-0.86] | 0.75 [0.65-0.85] | n/a |

### GEMINI 30 AI vs 53 real devices

| Check | Original files | Forwarded and re-saved | Centre-cropped | Default threshold, original files: AI caught / real flagged |
|---|---|---|---|---|
| CLIP detector (in the app, advisory) | 0.56 [0.43-0.69] | 0.50 [0.37-0.62] | 0.54 [0.42-0.66] | 3 of 30 / 4 of 53 |
| ELA | 0.18 [0.09-0.28] | 0.48 [0.33-0.61] | 0.18 [0.08-0.28] | 0 of 30 / 12 of 53 |
| JPEG ghost | 0.50 [0.37-0.63] | 0.34 [0.23-0.47] | 0.24 [0.14-0.35] | 0 of 30 / 0 of 53 |
| Noise residual | 0.66 [0.52-0.78] | 0.39 [0.27-0.52] | 0.45 [0.32-0.57] | 16 of 30 / 12 of 53 |
| Copy-move ORB | 0.33 [0.24-0.43] | 0.30 [0.23-0.37] | 0.41 [0.33-0.50] | 1 of 30 / 8 of 53 |
| Copy-move SIFT | 0.21 [0.12-0.32] | 0.31 [0.20-0.43] | 0.33 [0.21-0.45] | 4 of 30 / 24 of 53 |
| Spectral FFT | 0.41 [0.29-0.54] | 0.17 [0.08-0.27] | 0.18 [0.10-0.28] | 0 of 30 / 0 of 53 |
| Spectral DCT | 0.29 [0.19-0.40] | 0.28 [0.18-0.40] | 0.21 [0.12-0.32] | 0 of 30 / 0 of 53 |
| ELA uniformity | 0.71 [0.57-0.84] | 0.85 [0.76-0.92] | 0.77 [0.67-0.86] | 0 of 30 / 0 of 53 |
| Upscale | 0.39 [0.28-0.51] | 0.34 [0.23-0.47] | 0.42 [0.30-0.53] | 0 of 30 / 3 of 53 |
| Recapture | 0.81 [0.71-0.89] | 0.49 [0.47-0.50] | 0.50 [0.50-0.50] | 0 of 30 / 2 of 53 |
| PROBE: aspect ratio only | 0.96 [0.91-1.00] | 0.96 [0.91-1.00] | 0.50 [0.50-0.50] | n/a |
| PROBE: bytes per pixel only | 0.89 [0.81-0.96] | 0.84 [0.74-0.92] | 0.79 [0.68-0.88] | n/a |

### WEB-GENERATOR 22 AI vs 53 real devices

| Check | Original files | Forwarded and re-saved | Centre-cropped | Default threshold, original files: AI caught / real flagged |
|---|---|---|---|---|
| CLIP detector (in the app, advisory) | 0.80 [0.68-0.90] | 0.77 [0.66-0.87] | 0.78 [0.66-0.88] | 12 of 22 / 4 of 53 |
| ELA | 0.33 [0.20-0.46] | 0.30 [0.16-0.43] | 0.18 [0.08-0.28] | 2 of 22 / 12 of 53 |
| JPEG ghost | 0.60 [0.44-0.75] | 0.49 [0.32-0.66] | 0.49 [0.33-0.63] | 1 of 22 / 0 of 53 |
| Noise residual | 0.37 [0.24-0.52] | 0.27 [0.15-0.41] | 0.26 [0.15-0.39] | 2 of 22 / 12 of 53 |
| Copy-move ORB | 0.39 [0.27-0.51] | 0.39 [0.28-0.51] | 0.48 [0.37-0.59] | 1 of 22 / 8 of 53 |
| Copy-move SIFT | 0.28 [0.16-0.41] | 0.45 [0.30-0.60] | 0.48 [0.34-0.61] | 4 of 22 / 24 of 53 |
| Spectral FFT | 0.55 [0.40-0.68] | 0.35 [0.22-0.48] | 0.39 [0.25-0.53] | 0 of 22 / 0 of 53 |
| Spectral DCT | 0.49 [0.36-0.63] | 0.37 [0.23-0.51] | 0.41 [0.27-0.55] | 0 of 22 / 0 of 53 |
| ELA uniformity | 0.53 [0.37-0.67] | 0.65 [0.49-0.80] | 0.66 [0.50-0.81] | 0 of 22 / 0 of 53 |
| Upscale | 0.44 [0.27-0.61] | 0.40 [0.25-0.55] | 0.47 [0.31-0.62] | 4 of 22 / 3 of 53 |
| Recapture | 0.56 [0.45-0.67] | 0.49 [0.47-0.50] | 0.50 [0.50-0.50] | 0 of 22 / 2 of 53 |
| PROBE: aspect ratio only | 0.16 [0.05-0.28] | 0.17 [0.07-0.29] | 0.50 [0.50-0.50] | n/a |
| PROBE: bytes per pixel only | 0.83 [0.70-0.92] | 0.69 [0.55-0.82] | 0.69 [0.55-0.82] | n/a |

### For contrast: the same 52 AI images against the OLD 32 real photos (mostly scenery)

| Check | Original files | Forwarded and re-saved | Centre-cropped |
|---|---|---|---|
| CLIP detector (in the app, advisory) | 0.79 | 0.71 | 0.77 |
| ELA | 0.41 | 0.44 | 0.37 |
| JPEG ghost | 0.61 | 0.46 | 0.40 |
| Noise residual | 0.61 | 0.49 | 0.55 |
| Copy-move ORB | 0.46 | 0.45 | 0.48 |
| Copy-move SIFT | 0.47 | 0.51 | 0.50 |
| Spectral FFT | 0.64 | 0.43 | 0.45 |
| Spectral DCT | 0.64 | 0.58 | 0.56 |
| ELA uniformity | 0.60 | 0.63 | 0.57 |
| Upscale | 0.61 | 0.68 | 0.74 |
| Recapture | 0.76 | 0.50 | 0.50 |
| PROBE: aspect ratio only | 0.63 | 0.63 | 0.50 |
| PROBE: bytes per pixel only | 0.74 | 0.52 | 0.48 |

### CLIP detector, share of AI images flagged by generator (original files, LLR above 0)

| Generator | Flagged |
|---|---|
| gemini_3_1_flash (10) | 0 of 10 |
| gemini_3_1_flash_lite (10) | 3 of 10 |
| gemini_3_pro (10) | 0 of 10 |
| web:Adobe Firefly (6) | 2 of 6 |
| web:Bing Image Creator (6) | 5 of 6 |
| web:DALL-E (6) | 4 of 6 |
| web:Ideogram (2) | 1 of 2 |
| web:Midjourney (2) | 0 of 2 |
| REAL devices (53) | 4 flagged |
