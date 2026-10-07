# Public LB, not CV, chooses between submissions

The usual Kaggle advice is to trust local CV over the public LB, and `CLAUDE.md` used to say so. That advice assumes CV is scored against the same kind of labels as the leaderboard. Here it is not. Only 58 train Studies are Labelled (annotated like the test set). CV runs over the other ~4 300, against **Derived Labels**, which a local LLM read from the Reports. Their agreement with the annotations is κ ~0.58 on the locked split (note 008). In `009-baseline`, CV against them read 0.802, while the external check on the 58 read 0.865 over the same 11 Findings (note 009).

The private LB scores macro ROC AUC over the 12 Findings on part of the ~1 300 hidden test Studies, against real annotations. The public LB scores the same metric on the other part, against annotations of the same kind, probably a few hundred Studies; Kaggle does not publish the split. It is therefore the closest available estimate of the private score. Prevalence may differ between the public and private parts (`docs/competition/README.md`), but AUC depends little on prevalence.

**Decision** (grilling, 2026-10-07):

- **Public LB** decides between finished candidates, and it picks final submission 2 (the best held-out model). Every finished candidate is submitted.
- **5-fold CV on one Training Target version, against the noise floor** (~0.03 on one fold, note 010), decides whether a training or model change is worth submitting at all.
- **The external check** (the 58 Labelled Studies, held out) does the same for a label change, since CV against two Training Target versions does not compare.
- Public-LB differences under ~0.005 count as ties. A tie goes to the external check, and then to the simpler model.

**Considered options**:

- *CV first* (the old rule): it measures agreement with our own noisy labels, not with the annotations the competition uses.
- *External check first*: real annotations, but 58 Studies; one model's score moves by ~0.06 under the training seed alone (note 010).

**Consequences**:

- Overfitting the public LB is the known risk of this rule. We limit it by submitting only deliberate candidates (~10 in total), never variants tuned on LB feedback, and by keeping one final pick (the ensemble trained with the 58) that the public LB did not choose.
- Each candidate needs a Submission run on Kaggle, so submitting has to be one command (the host submit script).
