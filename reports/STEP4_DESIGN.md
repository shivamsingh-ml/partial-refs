# Step 4 design: our system (decided by Shivam, 2026-12-10)

**Goal (PAPER_PLAN step 4).** Our system = V2V2R + a per-tooth module + labels that do not teach silence +
thresholds instead of silence rules. It is trained once on the development cases and compared with the retrained
V2V2R baseline (job 635394) at the end (step 5, locked test set + centre A, scored once).

**Decided:** per-tooth module = the hand-made classifier, 'basic+histogram' features (D2, 2026-12-10).
**Decided (2026-12-10):** D4.1 (b), D4.2 (a), D4.3 out of fold, D4.4 (b) -- the suggestions below.
**Changed (2026-12-16):** D4.1 -> (a), the classifier decides the five per-tooth findings (fold-0 evidence: the report
models miss these findings, which (b) cannot repair; DECISIONS 2026-12-16).

The change against the baseline is kept to three parts, so each can be named in the paper. Everything else stays
V2V2R as trained in the baseline: same base model, LoRA arm, settings, images (our retrained segmentation),
questions, schema and report assembly.

## The three changes

| # | Change | Baseline (V2V2R) | Ours | Where in the code |
|---|---|---|---|---|
| A | **Per-tooth results as input** | tooth question shows the 9-panel image only | same image + one text line per tooth: the classifier's probability for filling, crown/bridge/implant, root canal filling, root-tip lesion, caries | a new optional block in the tooth prompt (`run_vqa_inference.TOOTH_USER_TEMPLATE`, used by training and inference alike, so prompts stay identical) |
| B | **Labels: "not mentioned" = unknown** | a finding no report mentions is trained as *absent* (V1) | trained as *absent* only if a report author who writes about that finding type read the case; otherwise the field is not trained (masked). Both reports of double-read cases used (union, as now) | the row build: an extra mask reason in `build_sft_targets.py` behind a switch, from the reader profiles (`partialref.propensity.readers`) |
| C | **Thresholds instead of silence rules** | weak finding types are switched off in the report (sentence switches / source rules tuned on V2V2R's validation cases) | the five per-tooth finding types are reported when the evidence passes a threshold chosen on held-back development cases; no finding type is switched off | post-processing, behind a switch (the V10 switches show the pattern) |

## Decisions (all taken as suggested, 2026-12-10)

| # | Question | Options | My suggestion |
|---|---|---|---|
| D4.1 | **What does the threshold in C act on?** | (a) the classifier probability alone, for the five types; (b) the report model's yes/no answer, kept only when the classifier agrees above a threshold; (c) the report model's own token probability for "true" | **(b)**: the report model still decides, the classifier filters its false alarms; simple to explain; (c) needs changes to how vLLM is called |
| D4.2 | **Which cases choose the thresholds?** | (a) hold back one development fold (84 cases): the report model trains on 336, thresholds are chosen on 84 it never saw; (b) train on all 420 and choose on the same cases (in-sample, biased) | **(a)**. Cost: our model trains on 336 cases, the baseline on 420 (minus 30 eval) -- this favours the baseline, which is the safe direction for the paper |
| D4.3 | **Classifier probabilities for the training rows** | the classifier must give a probability for every tooth of every development case, **out of fold** (a case's probability comes from a classifier that did not see it), otherwise the report model learns to trust a classifier that has seen the answers | out-of-fold on the five development folds; for test/centre A, a classifier trained on all development cases. Needs a small extension: today the classifier scores only teeth with a known label |
| D4.4 | **Ablation** (reviewers will ask which part helps) | (a) none; (b) one: "B + C without A" (labels and thresholds, no per-tooth input); (c) more | **(b)**: one extra training (~9 GPU h) isolates the per-tooth module, the paper's main claim |

## Order of work

| Step | What | Compute | Check before the next step |
|---|---|---|---|
| 4.1 | Classifier: out-of-fold probabilities for all development teeth; final classifier for test/centre A | CPU | AUCs equal the step-2 numbers on labelled teeth |
| 4.2 | Prompt block (A) and the "unknown" mask reason (B), each behind a switch; tests | CPU | with switches off, rows and prompts are byte-identical to the baseline's |
| 4.3 | Build our training rows (development cases minus the threshold fold) | CPU | counts by mask reason; how many "absent" labels become "unknown" |
| 4.4 | Check run (as for the baseline), then one training run | GPU ~15 min + ~8 h | loss against the baseline's curve |
| 4.5 | Answers on the threshold fold; choose thresholds (C) | GPU ~1.5 h (84 cases) | thresholds and their effect on the threshold fold, shown to you before step 5 |
| 4.6 | (D4.4 b) ablation training | GPU ~8 h | |
| 5 | Locked test set + centre A, both systems, once | GPU ~8 h (2 systems x 202 cases) | -- |

**GPU total for step 4 + 5:** about 26 A100-hours with the ablation (8 + 1.5 + 8 + 8, plus checks), about 18 without.

## Open points I cannot settle alone

- **Fields outside the five types** (eruption, bone loss, impaction, ...): no per-tooth module and no threshold;
  only change B applies. Fine for the paper's claim, but say so.
- **The reused teacher prose** (V2V2R's 27B descriptions) stays in our rows exactly as in the baseline, so it does
  not differ between the two systems.
- **Evaluation of caries and root-tip lesions** needs the dentist's sample check (you arrange it at the end);
  everything else is scored against the outlines and the reports.
