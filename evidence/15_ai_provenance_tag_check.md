# The AI-provenance tag check: what it reads, what forwarding does to it, and a defect that was fixed

## What the check reads
Stage 1 ("Photo details") looks inside the image file for two labels that an AI image generator can embed in the file's hidden header:
- the IPTC `DigitalSourceType` tag with an AI value (`trainedAlgorithmicMedia` or `compositeWithTrainedAlgorithmicMedia`). If found, the finding is red: "The file declares itself AI-generated."
- a C2PA marker (the content-credentials container). If found, it is shown as information only, with no effect on the verdict.

"Found" means a marker string was present in the first 400 KB or last 80 KB of the file. A C2PA signature is not verified. A file with neither label is not treated as evidence of anything.

## The labels are lost when a photo is re-saved or forwarded
One real tagged AI image from the test set (CLM-1059), then versions of the same pixels:

| Version | AI tag | C2PA marker | EXIF | Camera details |
|---|---|---|---|---|
| As the generator made it (1.8 MB) | found | found | none | none |
| Re-saved as JPEG, quality 90 | gone | gone | none | none |
| Shrunk to half size and re-saved at quality 40, like a forward | gone | gone | none | none |
| Re-saved with Pillow, no metadata copied | gone | gone | none | none |
| Phone-style screenshot (PNG) | gone | gone | none | none |

These re-saves were made with OpenCV and Pillow, not with real messaging apps, which differ.

**Across the 13 AI-made claims in the 66-claim set (8 generated, 5 AI-edited):** 7 carry the tag and a C2PA marker (CLM-1054, 1056, 1058, 1059, 1061, 1063, 1065) and 6 do not (CLM-1055, 1057, 1060, 1062, 1064, 1066). None of the other 53 claims carries either label. The engine still flagged five of the six untagged claims through other checks. CLM-1060 reads "Looks fine".

## Defect found and fixed: the check ignored the tag's value
The first version flagged a file as AI-generated whenever the tag name `DigitalSourceType` appeared, whatever its value. The tag is also used for other origins, for example ordinary camera capture. Tested with four values written into an otherwise plain photo:

| DigitalSourceType value | Before the fix | After the fix |
|---|---|---|
| trainedAlgorithmicMedia | flagged AI | flagged AI |
| digitalCapture | flagged AI | not flagged |
| computationalCapture | flagged AI | not flagged |
| negativeFilm | flagged AI | not flagged |

A false flag here was a red finding at score 0.97, which makes a claim "likely fraud" on its own. It never affected our results because none of the 53 non-AI claims carries the tag. The risk was a customer's honest photo from a device or app that records how it was captured. Real phone files were not tested, and the full IPTC value list could not be loaded, so the exact set of values in the wild is not known.

**Fix:** only the two "trained algorithmic" values count (`app/image_authenticity/detectors/watermark.py`). **Tests:** `build/test_ai_provenance.py` covers seven file variants and the re-save case (all pass against the repo and the deployed code). **Regression:** on all 66 claim photos the result is identical before and after (7 flagged, 0 changed), and the tagged sample still goes red and "likely fraud" through the engine.

## SynthID
SynthID is Google's invisible watermark in the pixels of images made by Google's AI. Google's own page ([deepmind.google/models/synthid](https://deepmind.google/models/synthid/)) says it is built to survive cropping, filters and lossy compression, says nothing about screenshots, and lists partners whose content the checker also covers (OpenAI, NVIDIA, Kakao, and Apple soon).
- A public way to check exists: the SynthID Detector web portal, and the Gemini app, Search and Chrome (upload a file and ask).
- **No API or SDK is documented**, so software cannot call it. That is why the workbench lists it as "not connected". Earlier wording in the app and decks said there was no public verifier at all; that was out of date and has been corrected.
- Not tested: whether Google's checker recognises our Gemini-made test images, especially the four that lost their tag (CLM-1060, 1062, 1064, 1066). Sending claim photos to a third party would need a privacy review, and "not found" would not mean real, since it covers only Google and its listed partners.
