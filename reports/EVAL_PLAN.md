# Step 5 evaluation plan (locked by Shivam, 2026-12-16)

Fixed BEFORE any test or centre-A output exists. After approval it is committed; any later change is logged in
DECISIONS.md with the reason, and reported in the paper as a deviation.

## 1. What is compared

| Version | Inference run | Five per-tooth findings decided by | Sentences for the five |
|---|---|---|---|
| V1 V2V2R as released | baseline | V2V2R's model (+ its source rules) | 2 of 5 (fillings, root canal fillings), as published |
| V2 V2V2R, all sentences on | baseline | V2V2R's model (+ its source rules; crowns from the mask crown list) | all 5 (`VQA_RENDER_FIVE`) |
| V3 V2V2R + classifier | baseline | per-tooth classifier, fold-0 thresholds | all 5 (+ `VQA_CLASSIFIER_FINAL`) |
| V4 our system | our trained system | per-tooth classifier, fold-0 thresholds | all 5 |

**Main comparison: V3 vs V2.** Same report model, same template; only who decides the five findings differs.
Secondary: V4 vs V2 (all our changes), V1 for reference (what V2V2R publishes).

Frozen inputs (recorded with sha256 in the run): baseline model `models/Qwen3.5-9B-AWQ-v2v2r-baseline`, our model
`models/Qwen3.5-9B-AWQ-system`, thresholds `results/system/20261216-1041-9f05427-system-thresholds-fold0/
classifier_thresholds.json`, classifier scores for test and centre A (`results/perception/20261211-1557-0cf78b2-
tooth-classifier-seg/scores.parquet`, source `all_dev`), our segmentation's masks. Decoding: submitted default with
`VQA_DECODE_SEED=0`; `VQA_STRICT_CALLS=1`. A case with a failed call is rerun once with `--resume`; if it still fails
it counts as an empty report for that version (number reported).

## 2. Cases

- **Locked test set, 107 cases (P/F/S): primary.**
- **Centre A, 95 cases: external, reported separately**, never pooled with the test set.
- Every case once; no case excluded after seeing outputs.

## 3. Unit and labels (the five findings)

- **Unit: every tooth position (case, FDI 11-48).** Independent of any segmentation, so all four versions are scored
  on exactly the same positions.
- **Labels from the reference reports** (parse run `results/extract/20261110-2029-f4df9e5-parse-qwen3-32b-v32-n0-
  615806`, already done; reader profiles from development cases only):
  positive = a report of the case by an author who writes about the type mentions it at this tooth;
  negative = such a report exists and does not; unknown = no such report (left out).
  Centre A: its authors have no profile (single reads), so every author counts as writing about every type
  (negative = not mentioned). Stated as a limitation; centre A is therefore the harsher, report-literal test.
- **Predictions from the report text**: the five template sentences (deterministic; checked 420/420 on fold 0).
  V1 never states caries, crowns or periapical lesions, so those are "no" for V1.

## 4. Metrics

**Primary, per finding type (test set):** precision, recall and F1 pooled over all labelled positions; and the
**difference V3 − V2 in F1** with a 95 % paired bootstrap interval over cases (2,000 resamples, seed 20261216).
One headline number: **macro-F1 over the five findings**, V3 − V2 with its interval.
No significance tests beyond the intervals; all five findings reported, none dropped.

**Secondary:**
1. Same table for V4 and V1, and for centre A.
2. **Per-case F1** (macro over cases, the challenge's way of averaging), five findings.
3. **Corrected precision** (`partialref.metrics.corrected`, HANDOFF §2.2), with prevalence and reporting propensity
   per finding from the development cases: credits a predicted finding no report mentions with its probability
   of being present.
4. **Against the outlines (test set only; centre A has none):** crowns per tooth from the reference outlines'
   crown label next to the tooth, the one of the five findings the outlines give truth for.
5. **Whole report** (all finding types, parsed from the generated reports with the same parser): V4 vs V2 on the
   findings outside the five, to show nothing else got worse. V1-V3 are identical outside the five by construction,
   so the parser runs on V2 and V4 only (about 2 × 202 reports, ~2-3 GPU-hours).
6. **Dentist's sample check** of caries and periapical lesions (arranged by Shivam): teeth where V2 and V3 disagree
   plus a random sample of each version's positives, shown blinded to the version; the dentist judges present /
   absent from the images. Sample size set with Shivam before the check.

7. **Challenge metrics, for comparability only** (added 2026-12-16, before any output; not used for conclusions):
   BLEU-4 and METEOR (captioning score = their mean), RadFact logical precision / recall / F1 (clinical score) and
   the challenge's final score 0.8 x clinical + 0.2 x captioning, with V2V2R's copy of the official scorer
   (`external/odin2026/vqa/code/official_ranking.py`, defaults incl. the normal-findings filter; radfact_lite
   version recorded). Judge: Qwen3-14B (bf16, max length 8192), as in V2V2R's own evaluation runs, served locally
   (to be downloaded again; job confirmed separately); if it cannot be used, any other judge is a logged deviation.
   All four versions, test and centre A. These metrics score against single reports and so reward silence; V1 may
   score well on them while stating less, which the paper shows next to the per-tooth result.

8. **Added 2026-12-16, before any output:** the crown finding is reported as "prosthesis at the tooth" (the label's
   meaning) with a crown-only sensitivity and hits by prosthesis type; periapical lesions split by the root canal
   filling label; per-case F1 averaged over cases with at least one positive label (same cases for all versions).

9. **Added 2026-12-16, before any output was seen:** V5 = the no-hint model (trained like V4 without the classifier
   scores in the prompt) with the classifier deciding, all sentences on. **V4 vs V5** isolates the hint (change A) on
   the final data, in addition to its fold-0 result; same metrics and bootstrap.

**Breakdowns (descriptive):** by centre within the test set (P, F, S); single- vs double-read cases.

## 5. What is not done

No threshold, rule, prompt or model change after test outputs are seen. No case-level inspection of test reports
for development purposes. Fold-0 numbers are not reported as results (only as how the thresholds were chosen).

## 6. Compute

| Job | GPU |
|---|---|
| Inputs for 202 cases (questions/images from our segmentation, as step 1) | CPU |
| Check run, 3 cases per inference run | ~0.2 h |
| Baseline + our system on 202 cases, one job | ~3.5 h (28 s/case/model measured on fold 0, job 638559) |
| Versions V1-V4 (post-processing, report writing), scoring | CPU |
| Parser on V2 and V4 reports (secondary 5) | ~2-3 h |
| RadFact judge on 4 versions x 202 reports (secondary 7); BLEU/METEOR on CPU | ~1-3 h |

## Decisions (Shivam, 2026-12-16: all five as written)

1. Unit = every tooth position (case, FDI 11-48).
2. Centre A labels: every author counts as writing about every type.
3. Primary metric = pooled F1 per finding and macro-F1, V3 − V2 with paired case bootstrap.
4. Whole-report parser on V2 and V4 only (secondary 5).
5. Dentist sample: design as in secondary 6, size agreed later.
