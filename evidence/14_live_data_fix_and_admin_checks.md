# Live demo-data fix and Admin page checks (workspace e2, 2026-12-03)

## 1. The demo tables no longer name the customer, and one false tracker entry is corrected

Three Delta tables in `image_authenticity.workbench` held demo rows that carried the customer's name in a person or owner column.

| Table | Column | Rows changed |
|---|---|---|
| `labels` | `reviewer` | 5 |
| `audit_log` | `actor` | 6 |
| `governance_items` | `owner` | 2 |
| `governance_items` | `status` and `notes` of the IP-retention row | 1 |

- **The name** was replaced with `insurance_firm` using a case-insensitive pattern replace. No other column contained it (checked column by column before the change).
- **The tracker row** "IP address retention (90 days)" said a scheduled purge job was active. No such job exists, and the prototype does not collect IP addresses. It now reads "Planned, not built", with that explanation in its notes.
- **Verified afterwards:** row counts unchanged (8, 30 and 6); zero rows in any of the three tables mention the customer; the synced Lakebase review queue has none either; the other columns of the changed rows are unchanged.
- **Rollback:** Delta table versions before the change were `labels` 6, `audit_log` 28 and `governance_items` 1. The later versions are the updates and automatic compaction. `RESTORE TABLE ... TO VERSION AS OF <version>` undoes it. Delta keeps the old values in table history until vacuumed.
- **Script:** `scrub_live_data.sql` in the deliverables folder (not in this repo, because it contains the pattern it removes).

## 2. The Admin page's "Preview" button works, and agrees with the weights analysis

The Preview button re-decides all 66 claims under proposed rule levels and reports how many would move queue. Run headlessly against live data. The expected values come from `13_decision_weights_sensitivity.md`, computed separately.

| Setting | Expected | Preview reported |
|---|---|---|
| Unchanged (review 0.45, investigator 0.75) | 0 | 0 of 66 claims would move queues |
| Investigator threshold 0.60 | 3 (firm calls on fraud 43 to 46) | 3 of 66 |
| Review threshold 0.0 | 9 (the 9 "looks fine" claims all go for a look) | 9 of 66 |
| Review threshold 0.70 | 0 (the review level has no effect above 0) | 0 of 66 |

The Review threshold slider now carries a help note saying it has no effect above 0 (`app/views/governance.py`).

## 3. Other pages, run against live data after the change

Methods and research (receipt row shows that uploads are read by a vision model), Check a new photo, Business view (51 of 52, $33,919, 43 firm calls, 6 of 14), Review queue (shows the renamed reviewers), Inspect a claim, Try a different method, Ask the data, and Admin (Legal tracker shows the corrected row; the audit log shows no customer name): all rendered without errors. The deployed code was confirmed byte-identical to the tested copy.
