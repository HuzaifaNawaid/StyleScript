# Style match test form (EV-04)

Source: SRS v2.1 Section 10.3 and Appendix C.

## Introduction shown to raters

"Each question shows a real handwriting sample (Image A) and two computer-generated pages (B and C). Choose the page that looks written by the same person as Image A. We do not collect your name."

## Per question

Image A (real sample of a writer). Image B and Image C (two generated pages of the same text). One required question:

**Which page, B or C, looks written by the same person as Image A?** ( ) B ( ) C

## Stimulus rules

- B and C use the same text. One comes from the matching writer's reference, the other from a different writer's reference.
- Which of B or C is correct is randomised per rater and question. Chance is 50%.
- 4 questions per rater.

## Building the forms

1. Write `questions.csv` with columns `question_id,real,match,other` (file names of Image A, the matching generated page and the other-writer generated page).
2. `python -m evaluation.human_study assign-style --questions questions.csv --raters 24 --out RESTRICTED/style`
3. `style_assignments_private.csv` lists, per rater ID (S01, ...), the questions in order, which file is shown as B and C, and the correct letter. Keep it private and build one form version per rater ID.

## Analysis

Export responses as CSV with columns `rater_id,item,answer` (item = question_id, answer = B or C), then:

`python -m evaluation.human_study analyze-style --responses responses.csv --key RESTRICTED/style/style_assignments_private.csv --out RESTRICTED/style`

It reports correct counts, accuracy with a Wilson 95% interval, chance (50%) and whether the 60% target is met.

The automatic secondary measure is `python -m evaluation.style --real REAL_DIR --generated GEN_DIR --out RESTRICTED/style/automatic.json`. It uses hand-crafted descriptors, not the Writer Check or the Style Encoder. Writer Check scores are only a diagnostic for known training classes and are never the style evidence.
