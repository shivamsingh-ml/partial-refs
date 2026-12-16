# Step 5 report: final run on the held-out cases (primary per-tooth results)

Date: 2026-12-16. Plan: `reports/EVAL_PLAN.md` (locked before any held-out output; amendments 7-9 also before output).

## 1. Runs and provenance

| What | Job | Commit | Output |
|---|---|---|---|
| Baseline (V2V2R retrained on 420 dev cases) and our system, 202 held-out cases, versions V1-V4 | 638872 (3 h 26 min, A100 40 GB) | 80ffbcf | answers/reports `data/final/20261216-1334-80ffbcf-final-638872`, counts `results/final/20261216-1334-80ffbcf-final-638872/counts.txt` |
| No-hint (ablation) model, same 202 cases, version V5 (written into the run folder above) | 638875 (1 h 43 min) | 0ef5e35 | counts `results/final/20261216-1346-0ef5e35-final-638875/counts.txt` |
| Scoring, test (107 cases) | srun, CPU | 8448ddd (clean) | `results/final/20261216-1334-80ffbcf-final-638872/score-test-8448ddd/` |
| Scoring, centre A / Sfax (95 cases) | srun, CPU | 8448ddd (clean) | `results/final/20261216-1334-80ffbcf-final-638872/score-external_A-8448ddd/` |

Scoring code unchanged since 80ffbcf (later commits: the V5 job script, `.gitignore`).

Completeness: 202/202 answered cases per model, 0 failed cases after the one retry, 0 `[ERROR]` lines; V1-V5 each
202/202 reports. Prompt check: our system's prompts carried the classifier block on 25/25 imaged teeth, the baseline's on 0.
One case per set has no usable reference report and therefore no labels (test F004, centre A A093). Labelled
positions: test 3,392 (106 cases x 32), centre A 3,008 (94 x 32).

Versions: V1 V2V2R as released; V2 V2V2R with all five sentences on; V3 V2V2R answers + classifier decides the five
findings (main comparison V3 vs V2); V4 our system + classifier decides; V5 no-hint model + classifier decides.

## 2. Headline: macro-F1 over the five findings (pooled over tooth positions)

| | V1 | V2 | V3 | V4 | V5 | **V3 - V2 [95 % paired case bootstrap]** |
|---|---|---|---|---|---|---|
| Test | 0.205 | 0.263 | 0.364 | 0.363 | 0.363 | **+0.101 [+0.061, +0.142]** |
| Centre A | 0.200 | 0.276 | 0.272 | 0.272 | 0.272 | **-0.004 [-0.029, +0.022]** |

Outcome scenario (as framed before the results): **B, a clear win on test and none on centre A.**

## 3. Per finding (pooled precision / recall / F1; predicted / positives)

Test:

| Finding | Positives | V2 P / R / F1 (pred) | V3 P / R / F1 (pred) | V3 - V2 F1 [CI] |
|---|---|---|---|---|
| Filling | 173 | 0.35 / 0.24 / 0.29 (119) | 0.35 / 0.39 / 0.37 (194) | +0.077 [-0.000, +0.157] |
| Prosthesis at the tooth | 215 | 0.49 / 0.20 / 0.29 (90) | 0.60 / 0.43 / 0.50 (154) | +0.210 [+0.132, +0.288] |
| Root canal filling | 126 | 0.78 / 0.70 / 0.74 (113) | 0.81 / 0.69 / 0.75 (107) | +0.010 [-0.070, +0.083] |
| Periapical lesion | 40 | 0.00 / 0.00 / 0.00 (4) | 0.17 / 0.10 / 0.13 (23) | +0.127 [+0.029, +0.244] |
| Caries | 45 | 0.00 / 0.00 / 0.00 (17) | 0.40 / 0.04 / 0.08 (5) | +0.080 [0.000, +0.192] |
| Crown only (sensitivity) | 87 | 0.33 / 0.26 / 0.29 (69) | 0.43 / 0.54 / 0.48 (109) | +0.185 [+0.067, +0.312] |

Centre A:

| Finding | Positives | V2 P / R / F1 (pred) | V3 P / R / F1 (pred) | V3 - V2 F1 [CI] |
|---|---|---|---|---|
| Filling | 284 | 0.28 / 0.24 / 0.26 (239) | 0.26 / 0.52 / 0.35 (571) | +0.086 [+0.025, +0.146] |
| Prosthesis at the tooth | 336 | 0.44 / 0.30 / 0.36 (227) | 0.27 / 0.47 / 0.34 (590) | -0.016 [-0.072, +0.037] |
| Root canal filling | 359 | 0.72 / 0.75 / 0.74 (373) | 0.63 / 0.65 / 0.64 (367) | -0.096 [-0.145, -0.044] |
| Periapical lesion | 36 | 0.00 / 0.00 / 0.00 (15) | 0.04 / 0.03 / 0.03 (25) | +0.033 [0.000, +0.113] |
| Caries | 38 | 0.03 / 0.03 / 0.03 (38) | 0.00 / 0.00 / 0.00 (1) | -0.026 [-0.088, 0.000] |
| Crown only (sensitivity) | 179 | 0.35 / 0.37 / 0.36 (194) | 0.19 / 0.58 / 0.29 (536) | -0.071 [-0.130, -0.010] |

Per-case F1 (cases with at least one positive), V2 -> V3: test filling 0.29 -> 0.43, prosthesis 0.33 -> 0.55,
root canal 0.74 -> 0.81, periapical 0 -> 0.14, caries 0 -> 0.05; centre A filling 0.27 -> 0.41, prosthesis
0.34 -> 0.37, root canal 0.72 -> 0.65, periapical 0 -> 0.05, caries 0.04 -> 0 (`metrics.csv`).

## 4. Secondary comparisons

- **V2 vs V1 (V2V2R's silenced sentences switched on, its own model deciding).** Prosthesis +0.289 [+0.220, +0.357]
  test, +0.355 [+0.294, +0.416] centre A; caries and periapical from the report model are almost never right (test:
  17 caries and 4 periapical calls, none correct; centre A: 1 of 38 caries calls, 0 of 15 periapical). Silencing
  caries and periapical was justified; silencing crowns cost recall.
- **V4 vs V3 and V5 vs V4 are zero by construction, not an empirical result.** With the classifier deciding the
  five findings, the report model's answers only decide which teeth are answered; V3, V4 and V5 differ by one filling
  call on test and not at all on centre A. These comparisons therefore say nothing about the hint or about training
  changes A and B for the five findings (this follows from the D4.1 design and should have been flagged when V5 was
  added). The evidence on the hint remains the fold-0 model-alone comparison (hint ~ no hint); V4 and V5 can still
  differ on whole-report metrics (challenge metrics, whole-report parser).
- **Prosthesis hits by type** (`prosthetic_hits_by_type.csv`), V2 -> V3: test crown 23 -> 47 of 87, fixed bridge
  26 -> 51 of 124, orthodontic 3 -> 6 of 30, removable 0 -> 4 of 16; centre A crown 67 -> 103 of 179, bridge 33 -> 53
  of 157, post-and-core 13 -> 22 of 35.
- **Positives at teeth the report model never answered** (pontics, missing teeth; a recall ceiling for every version):
  test prosthesis 76 of 215, filling 20 of 173, root canal 13 of 126; centre A prosthesis 83 of 336, root canal 17 of
  359, filling 11 of 284.
- **Periapical lesions by root canal filling** (V3): test root-filled teeth F1 0.21 (4 of 21 found, 18 calls),
  other teeth 0 (19 positives, 5 calls); centre A root-filled 0.06, other teeth 0.

## 5. Reading

- On the test centres (P/F/S, same scanners as development), per-tooth perception deciding the five findings beats
  the same report model deciding them: +0.10 macro-F1, driven by prostheses (+0.21), periapical lesions (+0.13) and
  fillings (+0.08); root canal fillings unchanged; caries nearly absent for every version.
- On centre A (new site), the classifier over-calls: predicted counts are about twice the positives for fillings,
  prostheses and crowns (571 / 284, 590 / 336, 536 / 179), against close counts on test. Recall rises, precision falls,
  and the net is zero; root canal fillings get worse. This matches what was seen before the final run (higher scores
  and more pulp mislabelling at centre A). The cut-offs were set on development data (P/F/S) and are not changed
  (locked plan); any per-site recalibration would be a separate, labelled analysis.

### 5.1 How far centre A can be read (interpretation added after the results, Shivam, 2026-12-16)

Centre A is weaker evidence than the test set, for reasons recorded before the final run:

1. **No image truth.** Centre A has no reference outlines (EVAL_PLAN §4 item 4, test only); the classifier measures our own
   predicted outlines there.
2. **No reader profiles.** Single reads, so every unmentioned finding counts as absent (EVAL_PLAN §3, "the harsher,
   report-literal test"). On P/F/S, findings an author never writes are not counted against a system; on centre A
   they are.
3. **Outside the classifier's training range.** Median feature distance to the nearest development tooth: test 1.21,
   centre A 2.94 (DECISIONS, step 4.1).

Consequences for reading the centre A numbers:

- **Recall is interpretable** (a written finding is almost always present): V3 raises recall for fillings
  (0.24 -> 0.52) and prostheses (0.30 -> 0.47), and lowers it for root canal fillings (0.75 -> 0.65). The root canal
  loss is a real loss at the new site.
- **Precision is not interpretable:** an unknown share of the extra calls may be findings the authors did not write.
  Corrected precision cannot resolve this for centre A, because it needs per-author reporting rates and centre A
  authors have none.
- **Framing for the paper:** the main claim rests on the test set; centre A is the pre-specified external check with
  report-only labels, reported in full, with the limits above. No number or plan item changes; centre A stays in.

## 6. Not yet done (EVAL_PLAN secondaries)

Corrected precision (test only, see 5.1); crowns against the hand-drawn outlines (test); challenge metrics (BLEU-4, METEOR, RadFact,
final score; GPU, needs approval); whole-report parser on V2 and V4 (GPU, needs approval); dentist's blinded check.
