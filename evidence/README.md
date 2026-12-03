# Evidence that the build ran

Every file here is real output captured from the e2 workspace, as text. Nothing is a screenshot.

| File | What it shows | How it was produced |
|---|---|---|
| `01_lakeflow_pipeline_output.md` | Row counts for bronze, silver and gold, the three landed batch files, decisions vs ground truth, top of the review queue | SQL queries on `image_authenticity.lakeflow.*` after pipeline update `25d39f9e` COMPLETED |
| `02_lakeflow_event_log.txt` | The pipeline's own event log: each flow planned, started, completed | `pipelines list-pipeline-events` |
| `03_genie_answers.md` | Five business questions asked of the Genie space: Genie's wording, generated SQL, returned rows | Genie Conversation API |
| `04_lakebase_smoke_test.json` | PostgreSQL 16 connection, the synced review queue (57 rows), a write and read-back in 14.7 ms | Serverless job run of `lakebase/setup_lakebase.py` |
| `05_app_page_tests.txt` | The new app pages rendered headlessly against real data (business metrics, a Genie answer, review page) | Streamlit AppTest, script in `app_page_tests.py` |
| `06_unity_catalog_governance.md` | Comments, tags (including personal-data tags on `claimant_id`) and grants as applied and read back | `uc/governance.sql` |
| `07_pre_merge_tests.txt` | 29 checks on a fresh clone of this branch: code and data hygiene, clean merge, parity with the live app, data and deck numbers, unit tests of the new code, live Genie, endpoint, pipeline and page tests | `pre_merge_tests.py` |
| `08_app_lakebase_writes.json` | What the live app wrote to Lakebase: the saved decision (CLM-1058) and its audit entry, read back from Postgres. App round trip measured at 457 ms | `lakebase/read_app_writes.py` |
| `09_clip_detector_validation.md`, `clip_detector_*.json` | The CLIP-based detector: port checked against the authors' scores image by image, live endpoint results on 84 held-out images and the 66 claims, latency, and where it does not help | `build/register_clip_detector.py`, `build/clipdet_port.py` |
| `10_reuse_dhash_and_lookalike_and_latency.md`, `10_*.json` | The two reuse methods that had not been measured (dHash 38%, look-alike search 25%), four receipt readers compared on 12 receipts, and latency by setup, check and model | held-out reuse images, saved tables, the app's `checks.py` |
| `11_ai_detection_matched_real_devices.md`, `11_*.json` | The AI-detection test repeated against 53 real photos of phones and electronics instead of mostly scenery. Corrects the CLIP detector's earlier 0.79 AUC and 0-of-32 false flags | `build/ml_v2_*.py` |
| `12_poc_sample_set_rebuilt.md`, `12_poc_authentic_devices_attribution.json` | The first proof of concept's sample set rebuilt with 18 real phone and electronics photos in place of flowers, with before-and-after pipeline results, caveats, and photo licences | `build/poc_rebuild_authentic_devices.py` |
| `13_decision_weights_sensitivity.md` | How much the stage weights and decision levels matter: 5,000 random weightings, one-stage-off tests and level sweeps, recomputed from the stored findings; also shows the 0.45 review level has no effect | `build/decision_sensitivity.py` |
| `14_live_data_fix_and_admin_checks.md` | The live demo tables cleaned of the customer name and a false tracker row corrected, with rollback versions; the Admin page's Preview tested against predicted results | the SQL editor; `app/views/governance.py` |
| `15_ai_provenance_tag_check.md` | What the AI-tag and C2PA check reads, what re-saving and forwarding do to the labels (tested on a real tagged image), the defect that flagged any value of the tag as AI (fixed, with tests), and where SynthID stands | `build/test_ai_provenance.py` |
| `../ML_EXPERIMENT.md`, `../wb_data/ml_exp/*.md`, `../wb_data/ml_v1/results.md` | The detection experiments: SSCD vs pHash vs ORB, CLIP and SPAI detectors, combiner tests | scripts in `build/` |

Data is synthetic claim records over public Wikimedia Commons photos. No customer data is used.
