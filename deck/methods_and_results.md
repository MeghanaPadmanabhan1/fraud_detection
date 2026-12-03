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
- **In app, advisory**: Runs in the app as a hint: never a "problem" by itself, but its score adds to the combined confidence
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
| **C2PA and IPTC provenance** | Reads signed content credentials and AI-source tags such as trainedAlgorithmicMedia. | Provenance | [C2PA spec](https://spec.c2pa.org/specifications/specifications/2.2/specs/ContentCredentials.html); [IPTC DigitalSourceType](https://cv.iptc.org/newscodes/digitalsourcetype/) | In app, default | Reads the AI tag and the C2PA marker only when present; a signature is not verified. Forwarding, re-saving or a screenshot removes them: 7 of 13 AI claims kept theirs, 6 lost them |
| **SynthID detector** | Google's invisible watermark check for Google-made images. | Watermark | In-house | Not connected | Google offers only a manual checker (portal, Gemini app), no API, so it cannot run automatically |

### Step 2. Seen before?

*Has this photo been used in another claim?* Compares the photo with every earlier claim.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Perceptual hash (pHash)** | Shrinks the photo to a tiny fingerprint and compares bit by bit. | Classical | [pHash](https://www.phash.org/); [pHash write-up](https://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html); [ImageHash library](https://github.com/JohannesBuchner/imagehash) | In app, default | Found 34% of altered copies and none of the crops or screenshots. 0 of 40 false hits |
| **Difference hash (dHash)** | Fingerprint built from brightness changes between neighbouring pixels. | Classical | [dHash write-up](https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html) | In app, option | Found 38% of altered copies and none of the crops or screenshots. 0 of 40 false hits |
| **Keypoint matching (ORB + RANSAC)** | Matches corner points between two photos and keeps those that agree on one geometric transform. | Classical | [ORB (Rublee 2011)](https://doi.org/10.1109/ICCV.2011.6126544); [RANSAC (Fischler 1981)](https://doi.org/10.1145/358669.358692) | In app, option | Found 79 of 80 altered copies. 3 of 40 false hits, all from one photo. 147 ms per query |
| **Simple look-alike search** | Compares small greyscale thumbnails by cosine similarity. | In-house | In-house | In app, option | Found 25% of altered copies and none of the crops, screenshots or relit copies. 0 of 40 false hits |
| **SSCD copy detection** | A learned model turns each photo into 512 numbers that survive crops, screenshots and re-saves. | Learned | [SSCD paper](https://arxiv.org/abs/2202.10261); [SSCD code](https://github.com/facebookresearch/sscd-copy-detection); [DISC21](https://ai.meta.com/datasets/disc21-dataset/) | In app, option | Found 80 of 80 altered copies, 0 of 40 false hits. Served on its own endpoint |

### Step 3. Signs of editing

*Does the photo look edited?* Pixel-level checks for local changes. Weak signals on their own.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Error Level Analysis (ELA)** | Re-saves the photo and shows where the error differs from the rest. | Classical | [ELA (Krawetz 2007)](https://www.hackerfactor.com/papers/bh-usa-07-krawetz-wp.pdf) | In app, default | Weak. Real device photos score higher than AI images (0.24 AUC). Also fires on forwarded genuine photos |
| **JPEG ghost** | Re-compresses at many qualities to find regions saved a different number of times. | Classical | [JPEG ghost (Farid 2009)](https://farid.berkeley.edu/downloads/publications/tifs09.pdf) | In app, default | Weak. 0.35 to 0.54 AUC on AI images against real device photos |
| **Noise residual** | Checks that camera grain is consistent across the photo (a simplified PRNU idea). | Classical | [PRNU (Lukas 2006)](https://doi.org/10.1109/TIFS.2006.873602) | In app, option | Flags 32 to 58% of genuine photos at its production threshold. Not in the default setup |
| **Copy-move (ORB)** | Matches points inside one photo to find a cloned region. | Classical | [ORB (Rublee 2011)](https://doi.org/10.1109/ICCV.2011.6126544); [Copy-move survey (Christlein 2012)](https://arxiv.org/abs/1208.3665) | In app, option | Dedicated copy-move checks score 0.64 to 0.74 AUC on cloned claims |
| **Copy-move (SIFT)** | The same idea with a slower, more thorough point detector. | Classical | [SIFT (Lowe 2004)](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf); [Copy-move survey (Christlein 2012)](https://arxiv.org/abs/1208.3665) | In app, option | As above. Slower |
| **Screenshot and re-photo detector** | Looks for the traces of a screenshot or a photographed screen. | In-house | In-house | In app, option | 0.75 AUC on screen recaptures. Flagged 50% of them at its threshold, 0 false alarms |
| **Resampling and upscale detector** | Finds the periodic pixel patterns left when an image is enlarged. | Classical | [Resampling (Popescu 2005)](https://farid.berkeley.edu/downloads/publications/sp05.pdf) | In app, default | 0.94 AUC on screen recaptures. Not useful for AI images (0.37 to 0.44 AUC) |

### Step 4, in the app

*Does the photo look AI-made or AI-altered?* No detector here is reliable alone. They give hints that a person weighs.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Vision models (Llama 4 Maverick, Claude Sonnet 5, Gemini 3.1 Pro, GPT-5)** | A multimodal model reads the scene and reports what looks wrong, with a probability. | Gen AI | [Foundation Model APIs](https://docs.databricks.com/aws/en/machine-learning/foundation-models/); [Llama 4](https://www.llama.com/models/llama-4/); [Claude models](https://docs.anthropic.com/en/docs/about-claude/models); [Gemini models](https://ai.google.dev/gemini-api/docs/models); [OpenAI models](https://platform.openai.com/docs/models) | In app, default | AUC on AI-made test claims: Llama 4 0.82, GPT-5 0.80, Claude 0.65, Gemini 0.35. Default is Llama 4 |
| **Spectral analysis (FFT, DCT)** | Measures the frequency pattern that image generators often leave. | Classical | [Up-convolution spectra (Durall 2020)](https://arxiv.org/abs/2003.01826); [Frequency analysis (Frank 2020)](https://arxiv.org/abs/2003.08685) | In app, option | 0.25 to 0.47 AUC against real device photos. Flagged none at its default threshold |
| **ELA uniformity** | Flags suspiciously even re-save patterns across the whole image. | In-house | [ELA (Krawetz 2007)](https://www.hackerfactor.com/papers/bh-usa-07-krawetz-wp.pdf) | In app, option | 0.64 to 0.76 AUC against real device photos, the best pixel check for AI images but weak. Flagged none at its default threshold |
| **CLIP-based AI-image detector** | A frozen CLIP backbone with a single trained layer, from Cozzolino et al. Flags above a fixed score. | Learned | [CLIP detector paper (Cozzolino 2024)](https://openaccess.thecvf.com/content/CVPR2024W/WMF/html/Cozzolino_Raising_the_Bar_of_AI-generated_Image_Detection_with_CLIP_CVPRW_2024_paper.html); [CLIP detector code](https://github.com/grip-unina/ClipBased-SyntheticImageDetection) | In app, advisory | 0.66 AUC against real device photos (0.56 on Gemini images). Flagged 15 of 52 AI images and 4 of 53 real photos. Flagged none of our 8 AI-generated claims |

### Step 4, tried, blocked or not yet run

*Does the photo look AI-made or AI-altered?* No detector here is reliable alone. They give hints that a person weighs.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **SPAI spectral detector** | Treats AI images as out-of-distribution in the frequency domain, at any resolution. | Learned | [SPAI paper (Karageorgiou 2025)](https://arxiv.org/abs/2411.19417); [SPAI code](https://github.com/mever-team/spai) | Tested, not in app | 0.55 to 0.73 AUC against the earlier, mismatched real photos (not re-run). Flagged 28 to 31% of them. 4.5 s per image on a laptop CPU |
| **TruFor localizer** | Fuses the image with a camera-noise fingerprint to map edited regions and score integrity. | Learned | [TruFor paper (Guillaro 2023)](https://arxiv.org/abs/2212.10957); [TruFor code](https://github.com/grip-unina/TruFor) | Licence blocks use | Not run. Licence limits use to informational and nonprofit purposes |
| **B-Free detector** | Trains on fakes made from real images with Stable Diffusion so content and format cannot be shortcuts. | Learned | [B-Free paper (Guillaro 2025)](https://arxiv.org/abs/2412.17671); [B-Free code](https://github.com/grip-unina/B-Free) | Licence blocks use | Not run. Licence prohibits profit-oriented use without authorisation |
| **UnivFD, NPR, Community Forensics, AIDE** | Other published detectors: frozen CLIP features, up-sampling traces, many-generator training, a harder benchmark. | Learned | [UnivFD (Ojha 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.html); [NPR (Tan 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Tan_Rethinking_the_Up-Sampling_Operations_in_CNN-based_Generative_Network_for_Generalizable_CVPR_2024_paper.html); [Community Forensics (2024)](https://arxiv.org/abs/2411.04125); [AIDE / Chameleon (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b0303773962ea1b5394c3a83cc7dd066-Abstract-Conference.html) | Not yet tried | Not run on our data |

### Step 5. Receipt

*Does the receipt back up the claim?* Reads the receipt and compares total, date and item with the claim.

| Method | What it does | Type | References | Status | What we measured |
|---|---|---|---|---|---|
| **Databricks document reader** | Extracts text and fields from the receipt image. | Platform | [ai_parse_document](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_parse_document) | In app, default | Caught all 5 wrong receipts and read all 12 receipts correctly. Used for the 66 stored claims; a new upload is read by the Llama 4 vision model instead, because the reader has no live path |
| **Vision-model receipt reading** | A multimodal model reads the receipt and returns total, date and item. | Gen AI | [Foundation Model APIs](https://docs.databricks.com/aws/en/machine-learning/foundation-models/) | In app, option | Used for new uploads (Llama 4). Right call on all 12 receipts. Llama 4 and Claude read every field; Gemini misread 2 |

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

### Results at a glance

**51 / 52** fraud claims flagged for a person · **43** firm "likely fraud" calls · **0 / 14** genuine claims given a firm call · **6 / 14** genuine claims sent for a look (43%) · **$33,919** of $34,618 fraud value flagged

- Reuse is the strongest result. SSCD found all 80 altered copies with no false hits; the quick fingerprint found a third.
- End to end on the 66 test claims: 51 of 52 fraud claims flagged, 43 firm calls, none on a genuine claim. The cost is that 6 of 14 genuine claims were sent for a look.
- Detecting edits at pixel level is weak. No pixel or learned check was reliable alone, so the editing checks only ever lead to "needs a look".
- Fully AI-generated photos are the weakest area. Against real photos of devices, no check was reliable (the best published detector scored 0.66 AUC), and a simple shortcut, file bytes per pixel, scored 0.86.
- A learned score looked better on fraud types it had seen, but lost its edge on a new type and missed every unseen receipt mismatch. The rules are steady, and every call comes with a reason a person can check.

### Step 1 · Photo details: Metadata checks flagged every date problem we planted

| We tested | Result | What we did |
|---|---|---|
| EXIF rules: camera date and device against the claim | 4 of 4 metadata-test claims flagged (2 future-dated, 2 old photos) | In the default setup |
| C2PA and IPTC AI tags in the file | Read when present. Forwarding or screenshotting a photo removes them. The test set has 7 AI claims with the tag and 6 without | In the default setup. A missing tag is not evidence either way |

*Source: the 66 test claims.*

### Step 2 · Seen before?: A learned model found every altered copy. The default quick fingerprint missed two thirds

| We tested | Result | What we did |
|---|---|---|
| Quick fingerprint (pHash) | 34% of 80 altered copies found. 0% of crops and screenshots. 0 false hits | Default setup. Fast, but misses crops |
| Keypoint matching (ORB) | 99% found (79 of 80). 3 false hits, all from one photo. 147 ms per query | Available as an option |
| Difference hash (dHash) | 38% found. 0% of crops and screenshots. 0 false hits | Available as an option |
| Simple look-alike search | 25% found. 0% of crops, screenshots and relit copies. 0 false hits | Available as an option |
| SSCD, a learned model | 100% found (80 of 80). 0 false hits on 40 unseen photos | Best result. One switch away under Compare methods; not yet the default |

*Held-out test: 80 altered copies (crop, screenshot, re-save, rotate and relight) and 40 unseen photos, against an index of 88. On the 66 claims, SSCD caught 85 to 94% of reuse claims at zero false alarms against 65% for the quick fingerprint.*

### Step 3 · Signs of editing: No pixel check was reliable alone, so they only raise "needs a look"

| We tested | Edited claims: splice, clone, upscale (AUC) | Screenshots and photos of screens (AUC) | What we did |
|---|---|---|---|
| Error Level Analysis (ELA) | 0.38 | 0.46 | Default. Weak signal |
| JPEG ghost | 0.57 | 0.77 | Default. Weak signal |
| Upscale detector | 0.57 | 0.94 | Default. Best on screens |
| Noise residual | 0.48 | 0.61 | Left out of the default: flagged 32 to 58% of genuine photos |
| Copy-move (ORB, SIFT) | 0.53, 0.55 | 0.62, 0.62 | Option |
| Screenshot and re-photo detector | 0.62 | 0.75 | Option. 0 false alarms |

*12 edited claims and 8 screen recaptures against 19 genuine photos; AUC 0.5 is a coin flip. End to end, the engine still flagged 4 of 4 splices, 4 of 4 clones and 4 of 4 upscaled claims (firm calls: 2, 2 and 4), because several checks add up.*

### Step 4 · Made by AI?: No detector caught AI images reliably, and simple shortcuts beat all of them

| We tested | AUC | AI images caught / real photos wrongly flagged | What we did |
|---|---|---|---|
| CLIP-based detector (published) | 0.66 (0.56 on Gemini) | 15 of 52 / 4 of 53 | In the app as a hint only |
| SPAI (published) | 0.55 to 0.73, earlier test | 30 of 52 / 9 of 32, earlier test | Left out: flags real photos, 4.5 s per image. Not re-run on the new photos |
| Spectral analysis (DCT, FFT) | 0.38, 0.47 | 0 of 52 / 0 of 53 | Option. Weak |
| ELA uniformity | 0.64 | 0 of 52 / 0 of 53 | Option. Weak |
| Shortcut probe: file bytes per pixel only | 0.86 | n/a | Scores higher than every detector |
| Shortcut probe: image shape only, Gemini images | 0.96 | n/a | Gemini images have fixed shapes |

*52 AI images (Gemini, Firefly, Bing, DALL-E, Ideogram, Midjourney) against 53 real photos of phones and electronics from Wikimedia Commons, original files, each check at its default threshold. Our first version used real photos that were mostly scenery, which flattered the detectors: the CLIP detector read 0.79 then and 0.66 now. Vision models on our 66 claims, AUC on AI-made claims: Llama 4 0.82, GPT-5 0.80, Claude 0.65, Gemini 0.35. The whole engine flagged 7 of the 8 AI-generated claims. SPAI was not re-run on the new photos.*

### Step 4 · The detector we added: The CLIP detector is a weak hint: near chance on Gemini images, and it flags some real device photos

| We tested | Result | What we did |
|---|---|---|
| Is our port faithful to the authors' code? | Same 0.793 AUC on 84 images. Largest score difference 0.0001 | Ported as published |
| Against 53 real device photos | 0.66 AUC overall, 0.56 on Gemini images. 15 of 52 AI images flagged, and 4 of 53 real photos flagged | Hint: its score adds to the combined confidence. With another warning sign (such as stripped photo details), a score of about 0.73 or more can tip a claim to likely fraud |
| Our 66 claims | 0 of 14 genuine flagged. None of the 8 AI-generated claims flagged | No verdict changes on this set |
| Speed through the app | Median 1.1 s per image | Always-on endpoint |

*Against device photos it scored 0.80 AUC on Bing, DALL-E, Firefly, Ideogram and Midjourney images, and 0.56 on Gemini images, which explains the misses on our Gemini-made claims.*

### Steps 5 and 7 · Receipt and review: All five mismatched receipts were caught, and decisions are stored in Postgres

| We tested | Result | What we did |
|---|---|---|
| Receipt reading (ai_parse_document) on the 5 stored mismatched receipts | All 5 flagged, all 5 as firm calls | In the default setup |
| Four receipt readers on 12 receipts (5 wrong, 7 right) | All four made the right call on all 12. Fields read right: document reader, Llama 4 and Claude 12 of 12; Gemini 10 of 12 | Document reader is the default for the stored claims; new uploads use Llama 4, the fastest (2.6 s) |
| Saving a reviewer's decision to Lakebase | 14.7 ms inside the database, 457 ms from the app. Read back from Postgres to confirm | Used for the live queue and audit log |

*The 457 ms includes opening a fresh secure connection for each write.*

### Step 6 · Verdict: A learned score looked better until a fraud type was new

| We tested | Result | What we did |
|---|---|---|
| Rules engine (in the app) | AUC 0.96. 88% of fraud caught at 0 false alarms | Used |
| Logistic regression on every signal | AUC 0.98. 76% at 0 false alarms, 97% at 1 | Not used |
| Random forest on every signal | AUC 0.96. 86% at 0 false alarms, 90% at 1 | Not used |
| Either, on a fraud type it had never seen | Logistic recall fell from 97% to 87%. Receipt mismatches fell from 100% to 0% | Kept the rules |

*66 claims, 14 genuine, so each false alarm moves a rate by 7 points. Folds were grouped by source photo.*

### End to end: 51 of 52 fraud claims flagged, none firmly on a genuine claim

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

### Four setups on the same 66 claims

| Setup | Fraud flagged | Firm calls on fraud | Genuine flagged | Firm calls on genuine | Fast-path median | What it uses |
|---|---|---|---|---|---|---|
| Production (default) | 51 / 52 | 43 | 6 / 14 | 0 | 118 ms | Quick fingerprint reuse; ELA, JPEG ghost, upscale; Llama 4 vision; document reader |
| Challenger A | 50 / 52 | 48 | 4 / 14 | 0 | 322 ms | Keypoint reuse; adds screenshot, SIFT clone checks; Claude vision plus spectral; vision-model receipt reading; AI explainer |
| Fast path only | 41 / 52 | 35 | 2 / 14 | 0 | 112 ms | Stages 0 to 3 only: no AI-model or receipt checks |
| Full forensic | 52 / 52 | 50 | 9 / 14 | 5 | 478 ms | Every available check on |

Fast-path time covers stages 0 to 3 only and excludes AI-model calls. Switching reuse to SSCD under Compare methods raised firm calls from 43 to 48 of 52 when we ran it live (observed in the app; not saved as an evidence file).

### Speed and platform results

| What | Measured |
|---|---|
| Fast-path checks, stages 0 to 3 (default setup) | Median 118 ms, 95th percentile 235 ms per claim. Excludes AI-model calls |
| SSCD endpoint | Median 468 ms per call over 208 calls. Vectors match local weights (cosine 1.0000) |
| CLIP detector endpoint | Median 1.1 s, 95th percentile 1.6 s through the app |
| SPAI on a laptop CPU (not in the app) | 4.5 s per image on our test photos, 2.2 s on re-saved ones |
| Pixel checks, per claim (median) | ELA 19 ms, JPEG ghost 54 ms, upscale 28 ms, screenshot detector 27 ms, clone check 13 to 36 ms, noise 4 ms, quick fingerprints 4 ms |
| Vision model reading a photo (median, 95th percentile) | Llama 4 3.3 s (4.5 s), GPT-5 4.9 s (6.6 s), Gemini 5.3 s (9.3 s), Claude 6.3 s (8.8 s) |
| Receipt reading (median) | Llama 4 2.6 s, Claude 3.7 s, Gemini 4.3 s. Document reader 6.75 s (one recorded figure) |
| Lakebase write and read-back | 14.7 ms inside the database. 457 ms from the app, because each write opens a fresh secure connection |
| Lakeflow pipeline | 66 claims landed in 3 files (30, 22, 14), 66 clean rows, 66 decisions, 57 in the review queue |
| Genie | 5 business questions answered with the SQL shown |
| Release checks | 29 automated checks passed on the shipped code. One real issue was found and fixed: the SSCD endpoint had reverted to scale-to-zero |

### How we measured

- Two test sets: the 66-claim set the app uses, and a held-out set of 52 AI images, 53 real photos of phones and electronics (matched in subject to the AI images) and 120 altered-copy queries, built after settings were frozen.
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
- AI-image tests used specific generators (Gemini image models, Firefly, Bing, DALL-E, Ideogram, Midjourney). New generators keep arriving. Results depend heavily on which real photos are used as the comparison: scenery flattered the detectors, device photos did not.
- No real adjudicated claims yet. A pilot with investigator labels is the next test.
