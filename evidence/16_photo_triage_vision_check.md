# Photo triage: vision check on the 66 claims

Model: `databricks-llama-4-maverick` (new fevm workspace), prompt in `models.TRIAGE_PROMPT`, quality limits from `checks.photo_quality`.
Script logic: `build/test_photo_triage.py` (engine, stubbed model) plus the live runs below. Data: 66 synthetic claims, 14 genuine.

| Run | Prompt | "Wrong object" flagged | Reading |
|---|---|---|---|
| 1 | Does the object match the claimed device? | 6 of 66 (2 genuine) | All six were phones where the claim named a brand ("Huawei P7", "OnePlus"). Too strict. |
| 2 | Same KIND of device, ignore brand, model, age | 2 of 66 (1 genuine) | Old feature phones judged "not a smartphone". |
| 3 | Any phone counts as the same kind | **0 of 66** | Final prompt. |

- **Forced mismatch:** a phone photo claimed as a "Dell laptop" came back `matches_claim: false` ("damaged smartphone"). One case only.
- **Background hint (>= 0.7):** 8 of 66 claims flagged, 1 of 14 genuine (a plain studio-like backdrop). Advisory only; it never stops the other checks. 0.7 is an untuned threshold.
- **Speed:** median 0.9 s, 95th percentile 2.2 s per photo (earlier estimate was about 3 s).
- **Quality limits:** all 66 photos pass (sharpest-to-blurriest range 36 to 5,990; blur limit 25). Blurring a genuine photo by sigma 7 drops sharpness below 8.
- **Caveats:** the prompt was tuned on these same 66 photos, so the 0 of 66 is not an independent result. There is one mismatch test. All data is synthetic. The background hint has no ground truth.
