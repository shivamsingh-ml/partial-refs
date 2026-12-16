"""Step 4.5, change C (reports/STEP4_DESIGN.md, D4.1 b): a tooth finding of the five per-tooth types is kept only when
the report model answers yes AND the per-tooth classifier's probability is at least a threshold t (one t per type).
t is chosen on the threshold fold (development fold 0, held out of the report model's training and scored out of fold
by the classifier) as the value that maximises pooled F1 against the report-derived tooth labels; t = 0 is "the model
alone". Ties go to the smallest t (least filtering).

What counts as the model's "yes" per type is the repo's reviewed mapping (partialref.baseline.v2v2r_vs_module.FIELDS):
any listed field true, e.g. crown/bridge/implant = full crown OR post-and-core, root canal filling = with_endo OR
post-and-core. Step 5's filter must switch off all fields of a type together. Bridge members (arch-level answers) are
not per-tooth fields and are outside this filter (stated in the paper). Answers are the model's own (before V2V2R's
source rules; stated).

Labels: partialref.perception.tooth_classifier's tooth_labels.parquet (positive = a report by an author who writes
about the type mentions it on this tooth; negative = such a report exists and does not; unknown = left out). Answers:
<case>_pred.json of run_vqa_inference. Every case of the threshold fold must have a prediction file for every model
(a case with a failed call, <case>_pred.failed.json, stops the run), so all models are compared on the same cases.

CAUTION in reading the output: with_t_* is the best of many t on the same teeth (optimistic); the difference to
alone_* is NOT the gain from C. The gain is measured once, at step 5, on cases not used here.

    python -m partialref.system.thresholds --answers data/system_answers/<run> --labels <clf run>/tooth_labels.parquet \\
        --scores <clf run>/scores.parquet --cases <threshold_cases.txt> --models system,ablation --out results/system/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from partialref.baseline.v2v2r_vs_module import FIELDS, MAX_MALFORMED
from partialref.provenance import write_provenance


def load_answers(pred_dir: Path) -> pd.DataFrame:
    """case_id, fdi, finding_type, yes (1.0 / 0.0; NaN when the tooth has no answer or a listed field is not a bool)."""
    rows = []
    for p in sorted(pred_dir.glob("*_pred.json")):
        pred = json.loads(p.read_text())
        for tk, tooth in (pred.get("teeth") or {}).items():
            fdi = int(tk.removeprefix("tooth_"))
            for t, fields in FIELDS.items():
                vals = [(tooth.get(f"tooth_{fdi}_{fact}") or {}).get(field) for fact, field in fields]
                ok = all(isinstance(v, bool) for v in vals)
                rows.append({"case_id": pred["case_id"], "fdi": fdi, "finding_type": t,
                             "detected": tooth.get("detected") == "yes",
                             "yes": float(any(vals)) if ok else np.nan})
    return pd.DataFrame(rows)


def prf(y: np.ndarray, yhat: np.ndarray) -> dict:
    tp, fp, fn = int((y & yhat).sum()), int((~y & yhat).sum()), int((y & ~yhat).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def choose(y: np.ndarray, yes: np.ndarray, p: np.ndarray) -> tuple[float, dict, pd.DataFrame]:
    """Best t (highest F1; ties -> the smallest t) for 'yes and p >= t', with the curve. Candidates: 0 and the
    midpoints between consecutive distinct scores of yes-teeth (so a tooth exactly at a candidate never decides it,
    whatever rounding step 5 uses)."""
    s = np.unique(p[yes])
    cands = np.concatenate([[0.0], (s[:-1] + s[1:]) / 2]) if len(s) else np.array([0.0])
    curve = pd.DataFrame([{"t": float(t), **prf(y, yes & (p >= t))} for t in cands])
    best = curve.loc[curve["f1"].fillna(-1).idxmax()]
    return float(best["t"]), best.to_dict(), curve


def run(answers: Path, labels: pd.DataFrame, scores: pd.DataFrame, models: list[str],
        cases: list[str]) -> tuple[pd.DataFrame, dict]:
    want = set(cases)
    lab = labels[labels["case_id"].isin(want)].melt(id_vars=["case_id", "fdi_report"], value_vars=list(FIELDS),
                                                    var_name="finding_type", value_name="y")
    lab = lab.rename(columns={"fdi_report": "fdi"})
    sc = scores[scores["case_id"].isin(want)].rename(columns={"fdi_report": "fdi"})
    if not (sc["source"] == "fold0").all():
        raise SystemExit(f"threshold-fold scores must come from the fold-0 model, got {sorted(set(sc['source']))}")
    sc = sc[["case_id", "fdi", "finding_type", "p"]]
    out, curves, info = [], {}, {}
    for m in models:
        pdir = answers / m / "predictions"
        have = {p.name.removesuffix("_pred.json") for p in pdir.glob("*_pred.json")}
        failed = {p.name.removesuffix("_pred.failed.json") for p in pdir.glob("*_pred.failed.json")}
        if want - have:
            raise SystemExit(f"{m}: {len(want - have)} threshold-fold case(s) without a prediction "
                             f"({len(failed & want)} with failed calls): {sorted(want - have)[:10]}")
        a = load_answers(pdir)
        a = a[a["case_id"].isin(want)]
        d = (a.merge(lab, on=["case_id", "fdi", "finding_type"], how="outer", validate="one_to_one")
              .merge(sc, on=["case_id", "fdi", "finding_type"], how="left", validate="many_to_one"))
        malformed = int((d["detected"].fillna(False).astype(bool) & d["yes"].isna()).sum())
        info[m] = {"cases": len(want), "answer_cells": int(d["yes"].notna().sum()),
                   "labelled_cells": int(d["y"].notna().sum()),
                   "labelled_without_answer": int((d["y"].notna() & d["yes"].isna()).sum()),
                   "detected_but_malformed": malformed,
                   "answered_without_label": int((d["yes"].notna() & d["y"].isna()).sum()),
                   "used_without_score": int((d["y"].notna() & d["yes"].notna() & d["p"].isna()).sum())}
        if malformed > MAX_MALFORMED * max(int(d["detected"].fillna(False).astype(bool).sum()), 1):
            raise SystemExit(f"{m}: {malformed} detected teeth with malformed fields (> {MAX_MALFORMED:.0%})")
        u = d[d["y"].notna() & d["yes"].notna() & d["p"].notna()]
        for t in FIELDS:
            x = u[u["finding_type"] == t]
            if x.empty:
                continue
            y, yes, p = x["y"].to_numpy() == 1, x["yes"].to_numpy() == 1, x["p"].to_numpy()
            alone = prf(y, yes)
            t_best, best, curve = choose(y, yes, p)
            curves[f"{m}|{t}"] = curve
            # change C as decided 2026-12-16 (D4.1 a): the classifier alone decides; same selection rule (best F1,
            # midpoint candidates, ties -> smallest t)
            t_cl, cl, _ = choose(y, np.ones(len(y), bool), p)
            cl = {**cl, "t": t_cl}
            out.append({"model": m, "finding_type": t, "n_teeth": len(x), "n_pos": int(y.sum()),
                        "model_yes": int(yes.sum()), "t_chosen": bool(y.sum() > 0 and yes.sum() > 0),
                        "auc_classifier": _auc(y, p),
                        **{f"alone_{k}": v for k, v in alone.items()},
                        "t": t_best, **{f"with_t_{k}": best[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
                        **{f"classifier_alone_{k}": cl[k] for k in ("t", "precision", "recall", "f1")}})
    return pd.DataFrame(out), {"counts": info, "curves": curves}


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--cases", required=True, type=Path, help="the threshold fold's cases, one per line")
    ap.add_argument("--models", default="system,ablation")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    cases = [c for c in a.cases.read_text().split() if c]
    res, extra = run(a.answers, pd.read_parquet(a.labels), pd.read_parquet(a.scores), a.models.split(","), cases)
    a.out.mkdir(parents=True, exist_ok=False)
    res.to_csv(a.out / "thresholds.csv", index=False)
    pd.concat([c.assign(key=k) for k, c in extra["curves"].items()]).to_csv(a.out / "curves.csv", index=False)
    (a.out / "counts.json").write_text(json.dumps(extra["counts"], indent=1))
    # the classifier-alone thresholds (D4.1 a), the same for every model: {finding type: t}, for step 5
    cl = res.drop_duplicates("finding_type").set_index("finding_type")["classifier_alone_t"]
    if not (res.groupby("finding_type")["classifier_alone_t"].nunique() == 1).all():
        raise SystemExit("classifier-alone thresholds differ between models (they must use the same teeth)")
    (a.out / "classifier_thresholds.json").write_text(json.dumps({k: float(v) for k, v in cl.items()}, indent=1))
    write_provenance(a.out, extra={"answers": str(a.answers), "labels": str(a.labels), "scores": str(a.scores),
                                   "cases": str(a.cases), "counts": extra["counts"]})
    print(json.dumps(extra["counts"], indent=1))
    print("CAUTION: with_t_* and classifier_alone_* are each the best of many thresholds on these same teeth "
          "(optimistic); their difference to alone_* is not the gain from C (measured at step 5).")
    cols = ["model", "finding_type", "n_teeth", "n_pos", "model_yes", "alone_precision", "alone_recall", "alone_f1",
            "with_t_precision", "with_t_recall", "with_t_f1", "classifier_alone_precision", "classifier_alone_recall",
            "classifier_alone_f1", "auc_classifier", "t_chosen"]
    print(res[cols].round(3).to_string(index=False))
    print(res[["model", "finding_type", "t", "classifier_alone_t"]].to_string(index=False))   # full precision
    return 0


if __name__ == "__main__":
    sys.exit(main())
