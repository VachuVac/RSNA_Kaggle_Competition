---
name: validate-submission
description: Check a submission.csv against the competition contract before uploading or before trusting a CV-vs-LB comparison. Use when a submission file has been written, or when inference code that writes one has changed.
---

# Validate submission

The contract is `docs/competition/sample_submission.csv` plus the rules in `docs/competition/README.md`. Run every check; report each as pass/fail with the offending value.

1. **Header** equals the sample's header exactly, in order:
   `StudyInstanceUID,ACL,MCL,Medial Meniscus,Lateral Meniscus,Medial OA,Lateral OA,PF OA,Effusion,Synovitis,Baker's,Contusion,Fracture`
2. **Rows**: one per `StudyInstanceUID` in the `test.csv` the file was produced against; no duplicates, none missing, none extra.
3. **Values**: every label cell parses as a float in `[0, 1]`; no NaN, no empty cells.
4. **Not degenerate**: at least one column has more than one distinct value; a constant column scores AUC 0.5 and usually means a broken pipeline, not a decision.
5. **Filename** is `submission.csv` when produced by the Kaggle notebook path.

Completion: all five checks pass, or the failing check and the first offending row are reported. A file that fails any check is not uploaded.
