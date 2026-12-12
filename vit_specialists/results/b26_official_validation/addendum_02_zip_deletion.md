# B26 addendum 02 — deletion of the official validation zip after extraction (owner-approved 2026-12-04)

**Approval (owner, 2026-12-04).** "Delete the official validation zip after B26 extraction (MD5 recorded)."

**Procedure.** `b26/b26_zip_cleanup.sh` runs on the login node (nohup) and waits for `prepare_checks.json`. It deletes
the zip only if all of these hold:
- the download log records that the MD5 matched Synapse's;
- the checks report 219 cases;
- `data/official_val/extracted/` holds 219 case folders with 4 images each.

**Manifest:** `addendum_02_zip_manifest.json`. It records the file name, Synapse ID, bytes, MD5, the extracted and cached
case counts, and the deletion time. To recover the zip: `synapse get syn51514110`.
