# B26 addendum 05: slot 15 (B1 R4) is withdrawn; B26 ends with slot 14 (owner's correction, 2026-12-12)

> "Correction: B26_15 (B1 verifier) is not submitted, per B1 addendum 04. Remove it from the upload schedule and
> checklists. B26 ends with B26_14 on 18 December." (owner, 2026-12-12)

## What was already decided
B1 addendum 04 (`results/b25_b1/addendum_04_negative_result_and_r8_r9.md`, owner's decisions of 2026-12-06, hashed),
section 2.2: "B26 slot 15 is not used for B1 … There will be no official-validation number for B1."
The B26 pre-declaration (section 3, slot 7 / row 15, "26–31 Dec") was never updated to reflect this. No zip or checklist
for slot 15 was ever made.

## Corrections
1. **Schedule.** B26 has 14 submissions. With the owner's upload order, it ends with B26_13 and B26_14 on 2026-12-18:
   - 2026-12-12: B26_02, plus B30_01 (not B26);
   - 2026-12-13: B26_03, 04;
   - 2026-12-14: 05, 06;
   - 2026-12-15: 07, 08;
   - 2026-12-16: 09, 10;
   - 2026-12-17: 11, 12;
   - 2026-12-18: 13, 14.

   The 26–31 December window is no longer reserved.
2. **B26 addendum 04, rule "Slot 15 (B1 R4) fills its row when scored"** is void. Everything else in addendum 04 stands.
3. **BrainLes paper (an error made during the final pass on 2026-12-12, corrected here).**
   - Table 3 listed a "B1 R4 (nnU-Net + verifier)" row.
   - The submission count read "of 15".
   - The text said official validation was pre-declared "and [for] the B1 verifier (R4)".

   These contradicted B1 addendum 04. The correction:
   - removes the row (`paper/scripts/make_numbers.py`), so `\OffValSubmissions` becomes 14 and the
     `\OffValBOneRFour*` macros disappear;
   - changes the sentence to "pre-declared for nnU-Net, B16, tiers (a)–(c) and nnU-Net + ViT, not for the SegMamba rows
     or the B1 verifier".

   No result, claim or other macro changes. The `check_offval_only.py` guard confirms that only `\OffVal*` macros
   changed.
4. **Checklists.** The 14 existing checklists (`checklists/01`–`14`) do not mention slot 15 and are unchanged.

The rebuilt PDFs and zips are recorded in `paper_table_log.md`.
