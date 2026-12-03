# Fraud Defence Workbench: methods and how they performed

Device-protection claims fraud, built end to end on Databricks. All results are from a synthetic test set of 66 claims built from public photos, plus a held-out set. Read them as direction, not a forecast.

## Part 1. The steps and the methods in each

Every claim passes through the same eight steps. Each step has several interchangeable methods. The app picks the methods per step (a "setup"), and the **Compare methods** page lets you swap them and re-run on all 66 claims.

| Step | Question | Methods that run in the app |
|---|---|---|
| 0. Capture | Was the photo taken cleanly? | Native upload |
| 1. Photo details | Does the photo's story match the claim? | EXIF rules, C2PA and IPTC provenance |
| 2. Seen before? | Has this photo been used in another claim? | Perceptual hash, Difference hash, Keypoint matching, Simple look-alike search, SSCD copy detection |
| 3. Signs of editing | Does the photo look edited? | Error Level Analysis, JPEG ghost, Noise residual, Copy-move, Copy-move, Screenshot and re-photo detector, Resampling and upscale detector |
| 4. Made by AI? | Does the photo look AI-made or AI-altered? | Vision models, Spectral analysis, ELA uniformity, CLIP-based AI-image detector |
| 5. Receipt | Does the receipt back up the claim? | Databricks document reader, Vision-model receipt reading |
| 6. Verdict | What is the decision, and why? | Rules engine, Template explainer, AI-model explainer |
| 7. Human review | Did we get it right? | Review queue and labels |

**Status key**

- **In app, default**: Runs in the default setup
- **In app, option**: Runs in the app when selected
- **In app, advisory**: Runs in the app as a hint only; cannot decide a claim
- **Tested, not in app**: Run on our data, left out on the evidence
- **Licence blocks use**: Licence limits use to non-profit; not run
- **Not yet tried**: Published, not run on our data
- **Not connected**: Listed in the app, not connected

### Step 0. Capture

*Was the photo taken cleanly?* How the photo enters the system.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Native upload (web or app)** | The photo arrives as an ordinary file upload. | Channel | In-house | In app, default | Used for every claim and upload |
| **Signed capture at the source** | A capture app signs the photo when it is taken, so provenance starts at the camera. | Provenance | [C2PA spec](https://spec.c2pa.org/specifications/specifications/2.2/specs/ContentCredentials.html) | Not connected | Needs a capture app in the claim channel. Not built |

### Step 1. Photo details

*Does the photo's story match the claim?* Reads what the file says about itself and compares it with the claim.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **EXIF rules** | Camera date and device against the claim, editing-software tags, stripped metadata. | Rules | [EXIF](https://www.loc.gov/preservation/digital/formats/fdd/fdd000146.shtml) | In app, default | Flagged all 4 metadata-test claims (future date, old photo) |
| **C2PA and IPTC provenance** | Reads signed content credentials and AI-source tags such as trainedAlgorithmicMedia. | Provenance | [C2PA spec](https://spec.c2pa.org/specifications/specifications/2.2/specs/ContentCredentials.html); [IPTC DigitalSourceType](https://cv.iptc.org/newscodes/digitalsourcetype/) | In app, default | Proves origin only when present. Test set has 7 AI claims with the tag intact and 6 with it stripped |
| **SynthID detector** | Google's invisible watermark check for Google-made images. | Watermark | In-house | Not connected | No public verifier. Not available |

### Step 2. Seen before?

*Has this photo been used in another claim?* Compares the photo with every earlier claim.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Perceptual hash (pHash)** | Shrinks the photo to a tiny fingerprint and compares bit by bit. | Classical | [pHash](https://www.phash.org/); [pHash write-up](https://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html); [ImageHash library](https://github.com/JohannesBuchner/imagehash) | In app, default | Found 34% of altered copies and none of the crops or screenshots. 0 of 40 false hits |
| **Difference hash (dHash)** | Fingerprint built from brightness changes between neighbouring pixels. | Classical | [dHash write-up](https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html) | In app, option | Same family as pHash. Not measured separately |
| **Keypoint matching (ORB + RANSAC)** | Matches corner points between two photos and keeps those that agree on one geometric transform. | Classical | [ORB (Rublee 2011)](https://doi.org/10.1109/ICCV.2011.6126544); [RANSAC (Fischler 1981)](https://doi.org/10.1145/358669.358692) | In app, option | Found 79 of 80 altered copies. 3 of 40 false hits, all from one photo. 147 ms per query |
| **Simple look-alike search** | Compares small greyscale thumbnails by cosine similarity. | In-house | In-house | In app, option | Not measured separately |
| **SSCD copy detection** | A learned model turns each photo into 512 numbers that survive crops, screenshots and re-saves. | Learned | [SSCD paper](https://arxiv.org/abs/2202.10261); [SSCD code](https://github.com/facebookresearch/sscd-copy-detection); [DISC21](https://ai.meta.com/datasets/disc21-dataset/) | In app, option | Found 80 of 80 altered copies, 0 of 40 false hits. Served on its own endpoint |

### Step 3. Signs of editing

*Does the photo look edited?* Pixel-level checks for local changes. Weak signals on their own.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Error Level Analysis (ELA)** | Re-saves the photo and shows where the error differs from the rest. | Classical | [ELA (Krawetz 2007)](https://www.hackerfactor.com/papers/bh-usa-07-krawetz-wp.pdf) | In app, default | Weak. 0.41 AUC on AI images. Also fires on forwarded genuine photos |
| **JPEG ghost** | Re-compresses at many qualities to find regions saved a different number of times. | Classical | [JPEG ghost (Farid 2009)](https://farid.berkeley.edu/downloads/publications/tifs09.pdf) | In app, default | Weak. 0.40 to 0.61 AUC on AI images depending on how the photo was shared |
| **Noise residual** | Checks that camera grain is consistent across the photo (a simplified PRNU idea). | Classical | [PRNU (Lukas 2006)](https://doi.org/10.1109/TIFS.2006.873602) | In app, option | Flags 32 to 58% of genuine photos at its production threshold. Not in the default setup |
| **Copy-move (ORB)** | Matches points inside one photo to find a cloned region. | Classical | [ORB (Rublee 2011)](https://doi.org/10.1109/ICCV.2011.6126544); [Copy-move survey (Christlein 2012)](https://arxiv.org/abs/1208.3665) | In app, option | Dedicated copy-move checks score 0.64 to 0.74 AUC on cloned claims |
| **Copy-move (SIFT)** | The same idea with a slower, more thorough point detector. | Classical | [SIFT (Lowe 2004)](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf); [Copy-move survey (Christlein 2012)](https://arxiv.org/abs/1208.3665) | In app, option | As above. Slower |
| **Screenshot and re-photo detector** | Looks for the traces of a screenshot or a photographed screen. | In-house | In-house | In app, option | 0.75 AUC on screen recaptures. Flagged 50% of them at its threshold, 0 false alarms |
| **Resampling and upscale detector** | Finds the periodic pixel patterns left when an image is enlarged. | Classical | [Resampling (Popescu 2005)](https://farid.berkeley.edu/downloads/publications/sp05.pdf) | In app, default | 0.94 AUC on screen recaptures. Best single pixel check on the AI set (0.74 AUC) |

### Step 4, in the app

*Does the photo look AI-made or AI-altered?* No detector here is reliable alone. They give hints that a person weighs.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Vision models (Llama 4 Maverick, Claude Sonnet 5, Gemini 3.1 Pro, GPT-5)** | A multimodal model reads the scene and reports what looks wrong, with a probability. | Gen AI | [Foundation Model APIs](https://docs.databricks.com/aws/en/machine-learning/foundation-models/); [Llama 4](https://www.llama.com/models/llama-4/); [Claude models](https://docs.anthropic.com/en/docs/about-claude/models); [Gemini models](https://ai.google.dev/gemini-api/docs/models); [OpenAI models](https://platform.openai.com/docs/models) | In app, default | AUC on AI-made test claims: Llama 4 0.82, GPT-5 0.80, Claude 0.65, Gemini 0.35. Default is Llama 4 |
| **Spectral analysis (FFT, DCT)** | Measures the frequency pattern that image generators often leave. | Classical | [Up-convolution spectra (Durall 2020)](https://arxiv.org/abs/2003.01826); [Frequency analysis (Frank 2020)](https://arxiv.org/abs/2003.08685) | In app, option | 0.64 AUC on AI images in original files, near chance after sharing. Flagged none at its default threshold |
| **ELA uniformity** | Flags suspiciously even re-save patterns across the whole image. | In-house | [ELA (Krawetz 2007)](https://www.hackerfactor.com/papers/bh-usa-07-krawetz-wp.pdf) | In app, option | 0.60 AUC. Flagged none at its default threshold |
| **CLIP-based AI-image detector** | A frozen CLIP backbone with a single trained layer, from Cozzolino et al. Flags above a fixed score. | Learned | [CLIP detector paper (Cozzolino 2024)](https://openaccess.thecvf.com/content/CVPR2024W/WMF/html/Cozzolino_Raising_the_Bar_of_AI-generated_Image_Detection_with_CLIP_CVPRW_2024_paper.html); [CLIP detector code](https://github.com/grip-unina/ClipBased-SyntheticImageDetection) | In app, advisory | 0.79 AUC held-out. Flagged 15 of 52 AI images and 0 of 32 real photos. Flagged none of our 8 AI-generated claims |

### Step 4, tried, blocked or not yet run

*Does the photo look AI-made or AI-altered?* No detector here is reliable alone. They give hints that a person weighs.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **SPAI spectral detector** | Treats AI images as out-of-distribution in the frequency domain, at any resolution. | Learned | [SPAI paper (Karageorgiou 2025)](https://arxiv.org/abs/2411.19417); [SPAI code](https://github.com/mever-team/spai) | Tested, not in app | 0.55 to 0.73 AUC. Flagged 28 to 31% of real photos. About 11 s per image on CPU |
| **TruFor localizer** | Fuses the image with a camera-noise fingerprint to map edited regions and score integrity. | Learned | [TruFor paper (Guillaro 2023)](https://arxiv.org/abs/2212.10957); [TruFor code](https://github.com/grip-unina/TruFor) | Licence blocks use | Not run. Licence limits use to informational and nonprofit purposes |
| **B-Free detector** | Trains on fakes made from real images with Stable Diffusion so content and format cannot be shortcuts. | Learned | [B-Free paper (Guillaro 2025)](https://arxiv.org/abs/2412.17671); [B-Free code](https://github.com/grip-unina/B-Free) | Licence blocks use | Not run. Licence prohibits profit-oriented use without authorisation |
| **UnivFD, NPR, Community Forensics, AIDE** | Other published detectors: frozen CLIP features, up-sampling traces, many-generator training, a harder benchmark. | Learned | [UnivFD (Ojha 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.html); [NPR (Tan 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Tan_Rethinking_the_Up-Sampling_Operations_in_CNN-based_Generative_Network_for_Generalizable_CVPR_2024_paper.html); [Community Forensics (2024)](https://arxiv.org/abs/2411.04125); [AIDE / Chameleon (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b0303773962ea1b5394c3a83cc7dd066-Abstract-Conference.html) | Not yet tried | Not run on our data |

### Step 5. Receipt

*Does the receipt back up the claim?* Reads the receipt and compares total, date and item with the claim.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Databricks document reader** | Extracts text and fields from the receipt image. | Platform | [ai_parse_document](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_parse_document) | In app, default | Flagged all 5 receipt-mismatch claims |
| **Vision-model receipt reading** | A multimodal model reads the receipt and returns total, date and item. | Gen AI | [Foundation Model APIs](https://docs.databricks.com/aws/en/machine-learning/foundation-models/) | In app, option | Used in the Challenger A and Full forensic setups |

### Step 6. Verdict

*What is the decision, and why?* Combines the checks that fired into one call with a written reason. Nothing is auto-denied.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Rules engine** | Any red finding means likely fraud, any amber means needs a look. Confidence combines fired checks by noisy-OR. | Rules | In-house | In app, default | 51 of 52 fraud claims flagged, 43 firm calls, none on a genuine claim |
| **Template explainer** | Writes the reason from fixed text built from the findings. No AI model. | Rules | In-house | In app, default | Used in every batch run, so results are repeatable |
| **AI-model explainer** | A model words the explanation from the findings. | Gen AI | [Foundation Model APIs](https://docs.databricks.com/aws/en/machine-learning/foundation-models/) | In app, option | Optional. Does not change the verdict |
| **One learned score instead of rules** | Logistic regression or random forest trained on every signal. | Learned | In-house | Tested, not in app | No better than the rules. On an unseen fraud type, recall fell from 97% to 87% |

### Step 7. Human review

*Did we get it right?* A person decides. Decisions are saved and feed the next round of tuning.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Review queue and labels** | Ranked queue, confirm or overturn, reason codes. Saved to Delta and to Lakebase. | Workflow | [Lakebase](https://docs.databricks.com/aws/en/oltp/) | In app, default | Lakebase write confirmed from the app: stored decision read back from Postgres |

### The platform underneath

| Component | What it does here | Documentation |
|---|---|---|
| Lakeflow pipelines + Auto Loader | Ingest raw claim files and photo metadata; bronze, silver (quality rules), gold. | [Lakeflow pipelines](https://docs.databricks.com/aws/en/ldp/); [Auto Loader](https://docs.databricks.com/aws/en/ingestion/cloud-object-storage/auto-loader/) |
| Unity Catalog | One catalog for tables, the claims volume and the two registered models; tags, comments, grants. | [Unity Catalog](https://docs.databricks.com/aws/en/data-governance/unity-catalog/) |
| Model Serving | Always-on endpoints for SSCD and the CLIP detector. | [Model Serving](https://docs.databricks.com/aws/en/machine-learning/model-serving/) |
| Foundation Model APIs | Llama 4, Claude, Gemini and GPT-5 for scene reading and receipt reading. | [Foundation Model APIs](https://docs.databricks.com/aws/en/machine-learning/foundation-models/) |
| Lakebase | Managed Postgres for the live review queue, decisions and audit log. | [Lakebase](https://docs.databricks.com/aws/en/oltp/) |
| Genie | Plain-English questions over the gold tables, showing the SQL. | [Genie](https://docs.databricks.com/aws/en/genie/) |
| Databricks Apps | The workbench investigators and managers use. | [Databricks Apps](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/) |

Links resolve, except publisher DOIs (IEEE, ACM) that block automated checks. They are the standard DOIs for the cited papers.

## Part 2. How it performed

### What the tests say

- Reuse is the strongest result. SSCD found all 80 altered copies with no false hits; the quick fingerprint found a third.
- End to end on the 66 test claims: 51 of 52 fraud claims flagged, 43 firm calls, none on a genuine claim. The cost is that 6 of 14 genuine claims were sent for a look.
- Detecting edits at pixel level is weak. No pixel or learned check was reliable alone, so the editing checks only ever lead to "needs a look".
- Fully AI-generated photos are the weakest area. Published detectors were unstable across generators, and shortcuts such as image shape rivalled them.
- A learned score looked better on fraud types it had seen, but lost its edge on a new type and missed every unseen receipt mismatch. The rules are steady, and every call comes with a reason a person can check.

### Result on the 66 test claims (default setup)

**51 / 52** fraud claims flagged for a person · **43** firm "likely fraud" calls · **0 / 14** genuine claims given a firm call · **6 / 14** genuine claims sent for a look (43%) · **$33,919** of $34,618 fraud value flagged

| Kind of fraud | Claims | Flagged | Firm calls |
|---|---|---|---|
| Reused photo, exact copy | 4 | 4 | 4 |
| Reused photo, re-saved copy | 3 | 3 | 3 |
| Reused photo, cropped | 3 | 3 | 1 |
| Screenshot of a photo | 4 | 4 | 3 |
| Photo of a screen | 4 | 4 | 4 |
| Wrong date or very old photo (metadata) | 4 | 4 | 4 |
| Spliced | 4 | 4 | 2 |
| Cloned region | 4 | 4 | 2 |
| Upscaled | 4 | 4 | 4 |
| AI-painted damage | 5 | 5 | 5 |
| Fully AI-generated | 8 | 7 | 6 |
| Receipt does not match | 5 | 5 | 5 |
| Genuine claims (should not be flagged) | 14 | 6 | 0 |

### Four setups compared on the same 66 claims

| Setup | Fraud flagged | Firm calls on fraud | Genuine flagged | Firm calls on genuine | Fast-path median | What it uses |
|---|---|---|---|---|---|---|
| Production (default) | 51 / 52 | 43 | 6 / 14 | 0 | 118 ms | Quick fingerprint reuse; ELA, JPEG ghost, upscale; Llama 4 vision; document reader |
| Challenger A | 50 / 52 | 48 | 4 / 14 | 0 | 322 ms | Keypoint reuse; adds screenshot, SIFT clone checks; Claude vision plus spectral; vision-model receipt reading; AI explainer |
| Fast path only | 41 / 52 | 35 | 2 / 14 | 0 | 112 ms | Stages 0 to 3 only: no AI-model or receipt checks |
| Full forensic | 52 / 52 | 50 | 9 / 14 | 5 | 478 ms | Every available check on |

Fast-path time covers stages 0 to 3 only. It excludes AI-model calls. Switching reuse to SSCD under Compare methods raised firm calls from 43 to 48 of 52 when we ran it live (observed in the app; not saved as an evidence file).

### Reuse detection (held-out: 80 altered copies, 40 unseen photos, 88 indexed)

| Method | Altered copies found | Crop | Screenshot | Re-saved | Rotated and relit | False hits (40 unseen) | Cost per query |
|---|---|---|---|---|---|---|---|
| Quick fingerprint (pHash) | 34% (27/80) | 0% | 0% | 100% | 35% | 0 | about 0 ms |
| Keypoint matching (ORB) | 99% (79/80) | 100% | 95% | 100% | 100% | 3 | 147 ms |
| SSCD (learned) | 100% (80/80) | 100% | 100% | 100% | 100% | 0 | 468 ms median endpoint call, then a dot product |

On the 66-claim set, SSCD caught 85 to 94% of reuse claims at zero false alarms against 65% for the quick fingerprint, and matched keypoint matching. Its advantage is that it scales to a large index with a single vector comparison. The SSCD authors report 90% precision above a 0.75 similarity on their benchmark; we use 0.60, set on our small index, so it needs re-checking at scale.

### Fully AI-made images: published detectors and our checks (52 AI images vs 32 real, AUC)

| Check | Original files | Forwarded and re-saved | Centre-cropped, metadata stripped | At default threshold (original files): AI caught / real flagged |
|---|---|---|---|---|
| CLIP-based detector (in the app, advisory) | 0.79 | 0.71 | 0.77 | 29% / 0% |
| SPAI (not in the app) | 0.73 | 0.55 | 0.60 | 58% / 28% |
| Upscale detector | 0.61 | 0.68 | 0.74 | 8% / 0% |
| Spectral, DCT | 0.64 | 0.58 | 0.56 | 0% / 0% |
| Spectral, FFT | 0.64 | 0.43 | 0.45 | 0% / 0% |
| ELA uniformity | 0.60 | 0.63 | 0.57 | 0% / 0% |
| Noise residual | 0.61 | 0.49 | 0.55 | 35% / 28% |
| JPEG ghost | 0.61 | 0.46 | 0.40 | 2% / 0% |
| Error Level Analysis (ELA) | 0.41 | 0.44 | 0.37 | 4% / 16% |
| Shortcut probe: file bytes per pixel only | 0.74 | 0.52 | 0.48 | n/a |
| Shortcut probe: aspect ratio only | 0.63 | 0.63 | 0.50 | n/a |

AUC is the chance a check ranks a random AI image above a random real one; 0.5 is a coin flip. Intervals are wide (for example 0.79, 95% interval 0.70 to 0.88). In original files the no-forensics shortcut probes rival most detectors, which is why we test on re-saved and cropped views as well.

#### By generator, at each detector's default threshold

| Generator (images) | CLIP detector caught | SPAI caught |
|---|---|---|
| Gemini 3.1 Flash (10) | 30% | 30% |
| Gemini 3.1 Flash-Lite (10) | 40% | 60% |
| Gemini 3 Pro Image (10) | 10% | 10% |
| Adobe Firefly (6) | 33% | 67% |
| Bing Image Creator (6) | 50% | 33% |
| DALL-E (6) | 67% | 83% |
| Ideogram (2) | 100% | 50% |
| Midjourney (2) | 50% | 0% |

The CLIP detector scored 0.59 to 0.72 AUC on Gemini images and about 0.89 on the other generators. Groups of 2 images are anecdotes.

#### Vision models on the 66-claim set

| Vision model | AUC on AI-made test claims |
|---|---|
| Llama 4 Maverick (default) | 0.82 |
| GPT-5 | 0.80 |
| Claude Sonnet 5 | 0.65 |
| Gemini 3.1 Pro | 0.35 |

### The CLIP detector inside the app

| Check | Result |
|---|---|
| Port against the authors' scores | Largest difference 0.0001 on 84 images. Same 0.793 AUC |
| Stored in 16-bit to fit serving | Largest difference 0.007. No verdict changed |
| Live endpoint, called by the app's own client | 84 of 84 calls worked. 0.794 AUC. No verdict changed |
| Held-out photos at the authors' threshold | 15 of 52 AI images flagged. 0 of 32 real photos flagged |
| The 66 test claims | 0 of 14 genuine flagged. None of the 8 AI-generated claims flagged. The 8 claims it did flag were already flagged, so no verdict changes |
| Speed through the app | Median 1.1 s, 95th percentile 1.6 s per image |
| Why it misses our AI claims | Gemini-made images are its weak spot: 0.59 to 0.72 AUC on Gemini, about 0.89 on other generators |

### Splices and cloned regions

- No pixel or learned check exceeded about 0.74 AUC on splice or copy-move claims. Dedicated copy-move checks scored 0.64 to 0.74 on cloned claims. Vision models were best (GPT-5: 0.84 splice, 0.91 copy-move).
- The noise-residual check flagged 32% to 58% of genuine photos at its production threshold, which is why it is not in the default setup.
- The heat map is a guide, not proof: it always lights up the busiest parts of a photo, even a genuine one.
- Dedicated forensic localizers such as TruFor were not tested; their licence blocks commercial use.

### One learned score versus the rules (66 claims, cross-validated)

| Method | AUC | Fraud caught at 0 false alarms | At 1 of 14 genuine | At 2 of 14 genuine |
|---|---|---|---|---|
| Rules engine (in the app) | 0.96 | 88% | 88% | 88% |
| Learned: logistic regression, all signals | 0.98 | 76% | 97% | 97% |
| Learned: random forest, all signals | 0.96 | 86% | 90% | 92% |

On a fraud type the learned model had never seen, recall fell from 97% to 87%, and it caught none of the receipt mismatches. The rules stay.

### Speed and platform results

| What | Measured |
|---|---|
| Fast-path checks, stages 0 to 3 (default setup) | Median 118 ms, 95th percentile 235 ms per claim. Excludes AI-model calls |
| SSCD endpoint | Median 468 ms per call over 208 calls. Vectors match local weights (cosine 1.0000) |
| CLIP detector endpoint | Median 1.1 s, 95th percentile 1.6 s through the app |
| SPAI on CPU (not in the app) | About 11 s per image |
| Lakebase write and read-back | 14.7 ms inside the database. 457 ms from the app, because each write opens a fresh secure connection |
| Lakeflow pipeline | 66 claims landed in 3 files (30, 22, 14), 66 clean rows, 66 decisions, 57 in the review queue |
| Genie | 5 business questions answered with the SQL shown |
| Release checks | 29 automated checks passed on the shipped code. One real issue was found and fixed: the SSCD endpoint had reverted to scale-to-zero |

### How we measured

- Two test sets: the 66-claim set the app uses, and a held-out set of 52 AI images and 32 real photos plus 120 altered-copy queries, built after settings were frozen.
- Three views of every image: as received; forwarded and re-saved (longest side 1024, JPEG quality 70, metadata stripped); centre-cropped (768 px, JPEG 75, metadata stripped).
- Measures: AUC (0.5 is a coin flip) with a 2,000-resample bootstrap 95% interval, recall at zero false alarms, and each check at its default threshold.
- Shortcut probes: image shape and file bytes per pixel alone, to catch detectors that score well for the wrong reason.
- Learned combiners were scored with folds grouped by source photo, and by holding out a whole fraud type.

### What the research literature says

- Best of 16 open detectors across 291 generators: 75% mean accuracy; only 18 to 30% on the newest commercial generators ([source](https://arxiv.org/abs/2602.07814))
- Open detectors lose about 45% AUC on images circulating in 2024 versus academic benchmarks ([source](https://arxiv.org/abs/2503.02857))
- Many detection datasets leak JPEG and size cues, so detectors can score well for the wrong reason ([source](https://arxiv.org/abs/2403.17608))
- A benchmark that trains on older generators and tests on newer ones ([source](https://arxiv.org/abs/2504.20865))

### Limits

- Small and synthetic: 66 claims built from public photos and made-up records. Only 14 are genuine, so one claim moves a rate by 7 points.
- Thresholds were frozen from the 66-claim set before the held-out tests, so held-out results were not tuned on.
- Reuse alterations were made by us (crop, screenshot in a viewer, heavy re-save, rotate and relight), not by real fraudsters. The index held 88 photos; a larger index produces more chance matches, so the SSCD threshold needs re-checking at scale.
- AI-image tests used specific generators (Gemini image models, Firefly, Bing, DALL-E, Ideogram, Midjourney). New generators keep arriving.
- No real adjudicated claims yet. A pilot with investigator labels is the next test.
