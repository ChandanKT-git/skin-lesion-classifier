# Phase 7 usability evaluation protocol

## Purpose

Assess whether three external clinical reviewers can safely navigate the research dashboard, understand its uncertainty and limitations, and complete the image triage and case-history workflows. This is a usability study of a research prototype, not clinical validation and not an assessment of diagnostic accuracy.

## Reviewers and setup

Recruit three clinicians with experience reviewing dermoscopic images. Record each reviewer's role and years of relevant experience without collecting patient data. Use a non-production environment and synthetic or appropriately authorized de-identified dermoscopic images. Do not connect the reviewers to identifiable case records. Provide a short orientation to the prototype's intended use and the persistent disclaimer; do not coach task completion.

## Session protocol

Run one 30–45 minute moderated session per reviewer. Ask reviewers to think aloud. Use the same sequence and image fixtures for each session:

1. Find the intended-use and limitation statements in Model Card.
2. Upload a valid dermoscopic image and explain the quality-gate feedback.
3. Review the seven calibrated class probabilities, inconclusive state, and any independent high-risk warning.
4. Explain what case-saving consent means, leave it unchecked, and confirm no case is stored.
5. Opt in for a second fixture, save it, find it in Case History, apply date/class/confidence/risk filters, and delete it after reading the confirmation control.
6. Open Metrics & Audit and distinguish pooled five-fold OOF results from the deployed single-fold model; locate melanoma recall, its interval where available, and the false-negative analysis.

### Phase 9 Dual-Persona Walkthrough Extension

1. **Doctor Persona (`Demo Doctor` or registered `doctor`):**
   - Sign in via the authentication gate and verify the `DOCTOR` badge in the sidebar.
   - Upload a dermoscopic image in `Upload & Triage`, review the plain-language takeaway and top-3 differential, attach a clinical note, check the consent box, and save.
   - Open `My Case History`, verify only the doctor's own cases and counts appear, append a follow-up clinical note, and review the `Model Evidence` summary.
2. **ML Reviewer Persona (`Demo ML Reviewer` or registered `ml_reviewer`):**
   - Sign out (verifying session reset) and sign in as `ML Reviewer`.
   - In `Inference Lab`, inspect the `QualityGate` Laplacian score, the `DecisionPolicy` rule trace table, and toggle `"View as Doctor"`.
   - Open `Review Queue`, filter by `unreviewed` and high-risk flags, inspect the doctor's saved case and clinical notes (read-only), submit an ML review verdict with failure-mode tags, export the filtered queue to CSV, and verify review analytics and the access log in `Metrics & Audit`.

Use a moderator checklist to capture completion, assistance, time on task, navigation errors, and any unsafe interpretation (especially treating an inconclusive output as benign or interpreting a risk flag as a diagnosis). Do not ask reviewers to make care decisions from prototype outputs.

## Measures and acceptance criteria

Report each reviewer separately and in aggregate: task completion (unassisted / assisted / not completed), time per task, errors, confidence rating (1–5), and verbatim usability comments with identifying details removed. Flag any safety-critical misunderstanding for immediate interface review. A usability pass requires all three reviewers to locate the research disclaimer and intended limitations, understand that inconclusive is not benign, identify that high-risk flags are independent of top-1 class, and correctly describe consent before saving. Report failures and disagreements; do not average away safety-critical findings.

## Outputs and privacy

Produce a dated summary of participants by role/experience band, protocol deviations, task results, issues ranked by severity, and recommended UI changes. Store notes without patient identifiers and retain them only under the study's approved governance process. This protocol does not establish clinical validity, safety, or regulatory status.
