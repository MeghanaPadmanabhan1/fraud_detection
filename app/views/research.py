"""Methods and research: every technique in the workbench, where it comes from, and how it measured on our test data.

A technique is listed under "In the app" only when it runs inside the workbench. Everything else says plainly why not.
"""
import pandas as pd
import streamlit as st

import ui

ui.css()

LIVE, TESTED, LICENCE, NEXT = "In the app", "Tested, not in the app", "Licence blocks use", "Not yet tried"

# (stage, technique, how it works in one line, source label, source url, status, what we measured)
ROWS = [
    ("Photo details", "EXIF rules", "Reads camera metadata: dates against the claim, editing-software tags, stripped data", "", "", LIVE,
     "Catches wrong dates and missing data. Easy to remove, so never used alone"),
    ("Photo details", "C2PA and IPTC provenance", "Reads signed content credentials and AI-source tags in the file", "C2PA spec",
     "https://spec.c2pa.org/specifications/specifications/2.2/specs/ContentCredentials.html", LIVE,
     "Proves origin only when present. Lost when a photo is forwarded or screenshotted"),
    ("Seen before?", "Perceptual hash (pHash)", "Shrinks the photo to a tiny fingerprint and compares", "", "", LIVE,
     "Found 34% of altered copies, 0 false hits. Misses crops and screenshots"),
    ("Seen before?", "Difference hash (dHash)", "Fingerprint built from brightness changes between neighbouring pixels", "", "", LIVE,
     "Same family as pHash. Not measured separately"),
    ("Seen before?", "Keypoint matching (ORB + RANSAC)", "Matches corner points between two photos and keeps those that agree on one transform", "", "", LIVE,
     "Found 79 of 80 altered copies, 3 false hits (all from one photo)"),
    ("Seen before?", "SSCD copy detection", "A learned model turns each photo into 512 numbers that survive crops and screenshots", "Pizzi et al., CVPR 2022",
     "https://arxiv.org/abs/2202.10261", LIVE, "Found 80 of 80 altered copies, 0 false hits on 40 unseen photos"),
    ("Signs of editing", "Error Level Analysis (ELA)", "Re-saves the photo and shows where the error differs", "", "", LIVE,
     "Weak signal. Also fires on forwarded genuine photos"),
    ("Signs of editing", "JPEG ghost", "Looks for regions saved a different number of times", "", "", LIVE,
     "Weak signal. Also fires on re-saved genuine photos"),
    ("Signs of editing", "Noise residual", "Checks that camera grain is consistent across the photo", "", "", LIVE,
     "Weak signal on its own"),
    ("Signs of editing", "Copy-move (ORB and SIFT)", "Matches points inside one photo to find a cloned region", "", "", LIVE,
     "All cloned test claims flagged; the heat map locates them only weakly"),
    ("Signs of editing", "Screenshot and re-photo detector", "Looks for traces of screenshots and photographed screens", "", "", LIVE,
     "All screenshot and re-photo test claims flagged"),
    ("Signs of editing", "Resampling / upscale detector", "Finds the pixel patterns left by enlarging an image", "", "", LIVE,
     "0.94 AUC on screen recaptures. Not useful for AI images (0.37 to 0.44 AUC)"),
    ("Made by AI?", "Spectral analysis (FFT and DCT)", "Measures the frequency pattern that generators often leave", "", "", LIVE,
     "0.25 to 0.47 AUC against real device photos. Treated as a hint"),
    ("Made by AI?", "ELA uniformity", "Flags suspiciously even re-save patterns across a whole image", "", "", LIVE,
     "0.64 to 0.76 AUC against real device photos, the best pixel check for AI images, but weak. Treated as a hint"),
    ("Made by AI?", "Vision models (Llama 4, Claude, Gemini, GPT-5)", "A multimodal model reads the scene and reports what looks wrong", "", "", LIVE,
     "A hint, not a verdict. The whole engine flagged 7 of 8 AI-generated claims"),
    ("Receipt", "Document and receipt reading", "Extracts total, date and item, then compares them with the claim", "", "", LIVE,
     "All 5 receipt-mismatch test claims flagged. The Databricks document reader serves the 66 stored claims; a new upload is read by the Llama 4 vision model"),
    ("Decision", "Rules engine and explainer", "Combines the fired checks by noisy-OR and writes a plain-English reason", "", "", LIVE,
     "51 of 52 fraud claims flagged, 43 firm calls, none on a genuine claim"),
    ("Made by AI?", "CLIP-based detector", "A lightweight classifier on CLIP features, trained on one generator's images",
     "Cozzolino et al., CVPRW 2024",
     "https://openaccess.thecvf.com/content/CVPR2024W/WMF/html/Cozzolino_Raising_the_Bar_of_AI-generated_Image_Detection_with_CLIP_CVPRW_2024_paper.html",
     LIVE, "Advisory hint on its own endpoint. Against 53 real device photos: 0.66 AUC (0.56 on Gemini images), flags 15 of 52 AI images and 4 of 53 real photos. On our 66 claims: 0 of 14 genuine flagged, and none of the 8 AI-generated claims (all Gemini images), so it changes no verdicts there"),
    ("Made by AI?", "SPAI spectral detector", "Treats AI images as out-of-distribution in the frequency domain, at any resolution",
     "Karageorgiou et al., CVPR 2025", "https://arxiv.org/abs/2411.19417", TESTED,
     "0.55 to 0.73 AUC against the earlier, mismatched real photos (not re-run). Flagged 28 to 31% of them. 4.5 s per image on a laptop CPU"),
    ("Decision", "Learned combiner", "A model trained to merge all signals into one score", "", "", TESTED,
     "No better than the rules. Recall fell from 97% to 87% on an unseen fraud type"),
    ("Signs of editing", "TruFor localizer", "Merges the image with a camera-noise fingerprint to map edited regions and score integrity",
     "Guillaro et al., CVPR 2023", "https://arxiv.org/abs/2212.10957", LICENCE,
     "Not run. Its licence limits use to informational and nonprofit purposes"),
    ("Made by AI?", "B-Free detector", "Trained on fakes made from real images with Stable Diffusion, so content and format cannot be shortcuts",
     "Guillaro et al., CVPR 2025", "https://arxiv.org/abs/2412.17671", LICENCE,
     "Not run. Its licence prohibits industrial or profit-oriented use without authorisation"),
    ("Made by AI?", "UnivFD (frozen CLIP features)", "Linear or nearest-neighbour classifier on frozen CLIP features",
     "Ojha et al., CVPR 2023",
     "https://openaccess.thecvf.com/content/CVPR2023/html/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.html",
     NEXT, "Not yet run on our data"),
    ("Made by AI?", "NPR up-sampling traces", "Looks at neighbouring-pixel relationships left by up-sampling layers", "Tan et al., CVPR 2024",
     "https://openaccess.thecvf.com/content/CVPR2024/html/Tan_Rethinking_the_Up-Sampling_Operations_in_CNN-based_Generative_Network_for_Generalizable_CVPR_2024_paper.html",
     NEXT, "Not yet run on our data"),
    ("Made by AI?", "Community Forensics", "Detector trained on 4,803 generators", "Park and Owens, 2024",
     "https://arxiv.org/abs/2411.04125", NEXT, "Not yet run on our data"),
    ("Made by AI?", "AIDE", "Detector built for the harder Chameleon benchmark", "Yan et al., ICLR 2025",
     "https://proceedings.iclr.cc/paper_files/paper/2025/hash/b0303773962ea1b5394c3a83cc7dd066-Abstract-Conference.html",
     NEXT, "Not yet run on our data"),
    ("Capture", "Signed capture at the source", "Photos taken in a controlled capture app carry cryptographic provenance", "Truepic and similar vendors",
     "https://www.truepic.com/vision/verisk/xactware", NEXT, "Needs the capture app in the claim channel. Not connected"),
]
df = pd.DataFrame(ROWS, columns=["Stage", "Technique", "How it works", "Source", "Link", "Status", "What we measured"])

st.markdown("## Methods and research")
st.caption("Every technique we use or tried, where it comes from, and how it did on our test data (66 claims plus a "
           "held-out set). A technique is listed as \"In the app\" only when it runs inside this workbench.")
counts = df.Status.value_counts()
c = st.columns(4)
for col, s in zip(c, [LIVE, TESTED, LICENCE, NEXT]):
    col.metric(s, int(counts.get(s, 0)))

tabs = st.tabs([f"{s} ({int(counts.get(s, 0))})" for s in [LIVE, TESTED, LICENCE, NEXT]])
notes = {
    LIVE: "These run when you open or upload a claim. Pick which ones to use under Compare methods.",
    TESTED: "We ran these on our held-out photos. They were not reliable enough to lead a decision, so they are not in the app.",
    LICENCE: "The authors' licence limits these to informational and nonprofit use. We have not run them. A commercial licence would be needed.",
    NEXT: "From the research literature. Not yet run on our data.",
}
for tab, s in zip(tabs, [LIVE, TESTED, LICENCE, NEXT]):
    with tab:
        st.caption(notes[s])
        view = df[df.Status == s].drop(columns=["Status"])
        st.dataframe(view, hide_index=True, use_container_width=True,
                     column_config={"Link": st.column_config.LinkColumn("Paper", display_text="open"),
                                    "How it works": st.column_config.TextColumn(width="large"),
                                    "What we measured": st.column_config.TextColumn(width="large")})

st.markdown("#### What the research says")
st.markdown(
    "- Off-the-shelf detectors for fully AI-generated images are not reliable yet. One 2026 study of 16 detectors across 291 generators "
    "found a best mean accuracy of 75% and only 18 to 30% on the newest commercial generators "
    "([arXiv 2602.07814](https://arxiv.org/abs/2602.07814)).\n"
    "- On media circulating in 2024, open-source image detectors lost about 45% AUC against academic benchmarks "
    "([Deepfake-Eval-2024](https://arxiv.org/abs/2503.02857)).\n"
    "- Many detection datasets leak JPEG and size cues, so detectors can score well for the wrong reason "
    "([Fake or JPEG?](https://arxiv.org/abs/2403.17608)). We saw the same: image shape alone separated one generator from real photos at 0.97.\n"
    "- Our design follows from this: provenance, reuse detection against earlier claims, receipt and metadata checks, and a person "
    "making the final call, with AI-image detectors used as hints only.")
