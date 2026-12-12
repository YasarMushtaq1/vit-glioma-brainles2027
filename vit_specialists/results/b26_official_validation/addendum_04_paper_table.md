# B26 addendum 04: filling the BrainLes paper's official-validation table after the freeze (owner's decision, 2026-12-12)

## Why
The BrainLes 2027 paper was frozen on 2026-12-12 with 1 of the 15 pre-declared B26 submissions scored (slot 1, nnU-Net
primary). Table 3 ("Official validation") shows the other rows as **TBD**. Under the freeze rule, new results go under a
new B-number. The owner approved one narrow exception: Table 3 may be filled as the remaining pre-declared B26 scores
return.
> "Write the B26 table addendum as above." (owner, 2026-12-12, answering the question of an exception for this table)

## What may change
Only the following, and only through `paper/scripts/make_numbers.py` reading
`results/b26_official_validation/scores/<slot>/submission.json`:
1. **Table 3 cells**: the `\OffVal*` macros, rendered into `paper/tables/official_table.tex`.
2. **The counts** `\OffValReturned` (submissions returned), `\OffValSubmissions` and `\OffValScans` (cases evaluated by
   the organisers).
3. **Rebuilt artefacts** that contain them: `main_anon.pdf`, `main_camera.pdf`, `supplement.pdf`, and the two code zips.
   The zips now include every returned `submission.json` automatically.

Nothing else may change: no other macro, sentence, table, figure, claim, or the abstract and conclusion. The paragraph
that refers to Table 3 was worded before this addendum so that it stays true for any number of returned rows ("rows not
yet scored are marked TBD … Official-validation scores are not used for any claim").

## Rules (unchanged from the B26 pre-declaration)
- **Source.** Scores are copied exactly as the Synapse dashboard displays them, one `submission.json` per slot, in the
  existing format. That means the zip name and SHA-256, the Synapse submission ID, the status history, the six lesion-wise
  values and `cases_evaluated`.
- **Seeded rows.** A seeded row (tiers (a), (b), (c), nnU-Net + ViT) is filled only when all three seeds have returned.
  It shows mean ± sample std. Until then it stays TBD.
- **No selection.** Nothing is selected, re-run or re-exported after a score is seen. An invalid submission is logged.
  Re-uploading the identical zip, same SHA-256, is allowed; the queue does not count invalid submissions. A row whose
  zip cannot be scored stays TBD.
- **Slot 15** (B1 R4) fills its row when scored.
- **Not B26.** The separate B30 submission (nnU-Net + size thresholds, R1) is not a B26 row. It does not enter Table 3 or
  any part of the BrainLes paper.

## Procedure for each update
1. Write the new `submission.json` file(s). Keep a copy of the current `paper/numbers.tex` as `numbers_before.tex`.
2. Run `bash paper/build.sh`.
3. Run `python3 paper/scripts/check_offval_only.py numbers_before.tex paper/numbers.tex`. It must pass: only `\OffVal*`
   macros may differ.
4. Check the three PDFs: zero errors, zero undefined references, no overfull box over 5 pt, and the body still within 12
   pages.
5. Rebuild the zips with `release/build_release.py`. Run `release/clean_folder_check.py` on both; both must pass.
6. Append one line to `results/b26_official_validation/paper_table_log.md` (not hashed): the date, the slots added, and
   the SHA-256 of the three PDFs and the two zips.

Any failure stops the update and is reported. Nothing is worked around.

## End
The table is frozen again at the first of these:
- the queue closes, 2027-01-01 07:59 UTC;
- the BrainLes camera-ready deadline;
- the owner says so.

Rows still unscored then stay TBD.
