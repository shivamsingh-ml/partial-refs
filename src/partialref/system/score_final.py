"""Step 5 scoring, primary and per-case metrics (reports/EVAL_PLAN.md, locked 2026-12-16; sections 3-4).

Unit: every tooth position (case, FDI 11-48). Labels from the reference reports with the development reader rule
(partialref.perception.tooth_classifier.tooth_labels / silent_authors; profiles from development cases only):
positive = a report by an author who writes about the type mentions it at this tooth; negative = such a report exists
and does not; unknown = left out. Centre A authors have no profile, so every author counts as writing about every
type. Cases whose reports could not be parsed get no labels (counted; decided by the parse, before any output).
Predictions: the five template sentences of each version's report (missing report = empty = no finding).

Metrics per version and finding: pooled precision / recall / F1 over labelled positions; macro-F1 over the five;
per-case F1 (mean over cases with at least one positive label or prediction for that finding). Comparison: paired
bootstrap over cases (2,000 resamples, seed 20261216) of the F1 difference B - A per finding and of the macro-F1.

    python -m partialref.system.score_final --run data/final/<run> --role test --out results/final/<run>/score-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from partialref.perception.tooth_classifier import EXCLUDE, TYPES, silent_authors, tooth_labels
from partialref.propensity.agreement import select_reports
from partialref.provenance import write_provenance

POSITIONS = [q * 10 + i for q in (1, 2, 3, 4) for i in range(1, 9)]
# the five template sentences (external/odin2026/vqa/code/synthesize_report.py; crown/caries: V2V2R's own templates,
# periapical: ours, VQA_RENDER_FIVE)
PATTERNS = {
    "Caries": r"Destructive caries involving (?:tooth|teeth) ([^.]*)\.",
    "ProstheticDevice": r"Prosthetic crown\(s\) on (?:tooth|teeth) ([^.]*)\.",
    "PeriapicalLesion": r"Periapical lesions? at (?:tooth|teeth) ([^.]*)\.",
    "EndodonticTreatment": r"Endodontic treatment involving teeth ([^.]*)\.",
    "ConservativeRestoration": r"Conservative composite restoration\(s\) on (?:tooth|teeth) ([^.]*)\.",
}
MANIFEST = Path("results/manifest/20261107-1830-c2aa718-manifest")
PARSE_RUN = Path("results/extract/20261110-2029-f4df9e5-parse-qwen3-32b-v32-n0-615806")
READERS = Path("results/propensity/20261111-2146-73f16cd-readers-dev")
SEED, N_BOOT = 20261216, 2000


def report_findings(text: str) -> dict[str, set[int]]:
    """{finding type: set of FDI} stated by the report's template sentences."""
    out = {}
    for t, pat in PATTERNS.items():
        teeth: set[int] = set()
        for m in re.findall(pat, text):
            teeth |= {int(x) for x in re.findall(r"\b([1-4][1-8])\b", m)}
        out[t] = teeth
    return out


def predictions(reports_dir: Path, cases: list[str]) -> pd.DataFrame:
    """case_id, fdi, finding_type, pred (0/1) for every position; a missing report states nothing."""
    if not reports_dir.is_dir():
        raise FileNotFoundError(f"no reports folder {reports_dir}")
    rows = []
    for c in cases:
        p = reports_dir / f"{c}.txt"
        f = report_findings(p.read_text(encoding="utf-8")) if p.is_file() else {t: set() for t in PATTERNS}
        for t in TYPES:
            rows += [{"case_id": c, "fdi": fdi, "finding_type": t, "pred": int(fdi in f[t])} for fdi in POSITIONS]
    return pd.DataFrame(rows)


def labels(cases: list[str], manifest: Path = MANIFEST, parse_run: Path = PARSE_RUN, readers: Path = READERS,
           min_n: int = 10) -> tuple[pd.DataFrame, dict]:
    """case_id, fdi, finding_type, y (1/0) for labelled positions; and counts (cases without usable reports)."""
    reps, bad = select_reports(manifest, parse_run, "en", "PFSA", EXCLUDE)
    bad_cases = {c for c, _ in bad}
    reps = reps[reps["case_id"].isin(set(cases)) & ~reps["case_id"].isin(bad_cases)][["case_id", "report_id", "report_x"]]
    inst = pd.read_parquet(parse_run / "instances_en.parquet")
    inst = inst[inst["case_id"].isin(set(reps["case_id"]))]
    silent = silent_authors(pd.read_csv(readers / "profiles.csv"), min_n)
    usable = sorted(set(reps["case_id"]))
    teeth = pd.DataFrame([{"case_id": c, "fdi_report": f} for c in usable for f in POSITIONS])
    lab = tooth_labels(teeth, reps, inst, silent).rename(columns={"fdi_report": "fdi"})
    lab = lab.melt(id_vars=["case_id", "fdi"], value_vars=TYPES, var_name="finding_type", value_name="y").dropna()
    info = {"cases": len(cases), "cases_with_labels": len(usable),
            "cases_without_usable_reports": sorted(set(cases) - set(usable)),
            "labelled_positions": {t: int((lab["finding_type"] == t).sum()) for t in TYPES},
            "positives": {t: int(lab.loc[lab["finding_type"] == t, "y"].sum()) for t in TYPES}}
    return lab, info


def prf(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return prec, rec, f1


def pooled(d: pd.DataFrame) -> pd.DataFrame:
    """d: case_id, finding_type, y, pred. Per finding: n, positives, predicted, precision, recall, F1; plus macro."""
    rows = []
    for t in TYPES:
        x = d[d["finding_type"] == t]
        y, p = x["y"].to_numpy() == 1, x["pred"].to_numpy() == 1
        pr, rc, f1 = prf(y, p)
        rows.append({"finding_type": t, "n": len(x), "positives": int(y.sum()), "predicted": int(p.sum()),
                     "precision": pr, "recall": rc, "f1": f1})
    out = pd.DataFrame(rows)
    return pd.concat([out, pd.DataFrame([{"finding_type": "macro", "f1": out["f1"].mean()}])], ignore_index=True)


def per_case_f1(d: pd.DataFrame) -> pd.DataFrame:
    """Mean over cases of the case's F1 per finding, over the cases with at least one positive label for that finding
    -- the same cases for every version (DECISIONS 2026-12-16, before any output)."""
    rows = []
    for t in TYPES:
        x = d[d["finding_type"] == t]
        f = [prf(g["y"].to_numpy() == 1, g["pred"].to_numpy() == 1)[2] for _, g in x.groupby("case_id")
             if (g["y"] == 1).any()]
        rows.append({"finding_type": t, "cases": len(f), "per_case_f1": float(np.mean(f)) if f else np.nan})
    return pd.DataFrame(rows)


def prosthesis_types(cases: list[str], parse_run: Path = PARSE_RUN) -> dict[tuple[str, int], set[str]]:
    """(case, FDI) -> prosthesis types (Crown, FixedBridge, PostAndCore, ...) of the ProstheticDevice mentions in the
    case's English reports (the parser's qualifiers)."""
    want, out = set(cases), {}
    for f in sorted((parse_run / "per_report").glob("*__en.json")):
        case = f.name.split("__")[0]
        if case not in want:
            continue
        for fd in (json.loads(f.read_text()).get("extraction") or {}).get("findings") or []:
            if fd.get("finding_type") != "ProstheticDevice":
                continue
            kinds = set(((fd.get("qualifiers") or {}).get("prosthesis_type")) or ["unspecified"])
            for t in fd.get("tooth_ids") or []:
                try:
                    out.setdefault((case, int(t)), set()).update(kinds)
                except (TypeError, ValueError):
                    pass
    return out


def crown_only(d: pd.DataFrame, kinds: dict) -> pd.DataFrame:
    """Sensitivity for the crown finding (DECISIONS 2026-12-16): positive = a ProstheticDevice positive with a crown
    mention at the tooth; negative = a ProstheticDevice negative; positives of other prosthesis types only (bridge
    span, orthodontic, removable, post) are left out. Prediction = the crown sentence, as for ProstheticDevice."""
    x = d[d["finding_type"] == "ProstheticDevice"].copy()
    crown = np.array([("Crown" in kinds.get((c, f), set())) for c, f in zip(x["case_id"], x["fdi"])])
    keep = (x["y"] == 0).to_numpy() | crown
    return x[keep].assign(finding_type="CrownOnly")


def hits_by_prosthesis_type(d: pd.DataFrame, kinds: dict) -> pd.DataFrame:
    """Descriptive: ProstheticDevice positives and hits per prosthesis type (a tooth can carry several types)."""
    x = d[(d["finding_type"] == "ProstheticDevice") & (d["y"] == 1)]
    rows = {}
    for c, f, p in zip(x["case_id"], x["fdi"], x["pred"]):
        for k in kinds.get((c, f), {"unspecified"}):
            r = rows.setdefault(k, {"prosthesis_type": k, "positives": 0, "hits": 0})
            r["positives"] += 1
            r["hits"] += int(p == 1)
    return pd.DataFrame(list(rows.values()))


def periapical_by_root_filling(d: pd.DataFrame) -> pd.DataFrame:
    """Descriptive: periapical-lesion precision / recall / F1 on positions whose root canal filling label is positive
    vs negative (V2V2R asks the periapical question for root-filled teeth)."""
    endo = d[d["finding_type"] == "EndodonticTreatment"].set_index(["case_id", "fdi"])["y"]
    x = d[d["finding_type"] == "PeriapicalLesion"].join(endo.rename("endo"), on=["case_id", "fdi"])
    rows = []
    for name, sel in (("root_filled", x["endo"] == 1), ("not_root_filled", x["endo"] == 0)):
        g = x[sel]
        pr, rc, f1 = prf(g["y"].to_numpy() == 1, g["pred"].to_numpy() == 1)
        rows.append({"subset": name, "n": len(g), "positives": int((g["y"] == 1).sum()),
                     "predicted": int((g["pred"] == 1).sum()), "precision": pr, "recall": rc, "f1": f1})
    return pd.DataFrame(rows)


def _f1_table(d: pd.DataFrame) -> np.ndarray:
    """Per case and finding: tp, fp, fn (array cases x types x 3), for fast bootstrap."""
    d = d.assign(tp=(d["y"] == 1) & (d["pred"] == 1), fp=(d["y"] == 0) & (d["pred"] == 1),
                 fn=(d["y"] == 1) & (d["pred"] == 0))
    g = d.groupby(["case_id", "finding_type"])[["tp", "fp", "fn"]].sum()
    cases = sorted(d["case_id"].unique())
    arr = np.zeros((len(cases), len(TYPES), 3))
    idx = {c: i for i, c in enumerate(cases)}
    for (c, t), r in g.iterrows():
        arr[idx[c], TYPES.index(t)] = r.to_numpy()
    return arr


def _f1(arr: np.ndarray) -> np.ndarray:
    tp, fp, fn = arr[..., 0], arr[..., 1], arr[..., 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """F1(b) - F1(a) per finding and macro, with a 95 % interval from resampling cases (same resample for both)."""
    if set(a["case_id"]) != set(b["case_id"]):
        raise ValueError("versions must be scored on the same cases")
    A, B = _f1_table(a), _f1_table(b)
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    diffs = np.empty((n_boot, len(TYPES) + 1))
    nan_resamples = np.zeros(len(TYPES), int)
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        fa, fb = _f1(A[s].sum(0)), _f1(B[s].sum(0))
        diffs[i, :-1] = fb - fa
        ok = ~np.isnan(fa) & ~np.isnan(fb)                 # macro over the same findings for both versions
        nan_resamples += ~ok
        diffs[i, -1] = fb[ok].mean() - fa[ok].mean() if ok.any() else np.nan
    point_a, point_b = _f1(A.sum(0)), _f1(B.sum(0))
    point = np.append(point_b - point_a, np.nanmean(point_b) - np.nanmean(point_a))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5], axis=0)
    return pd.DataFrame({"finding_type": TYPES + ["macro"], "diff_f1": point, "ci_low": lo, "ci_high": hi,
                         "resamples_with_undefined_f1": list(nan_resamples) + [int(nan_resamples.max())]})


def unanswered_positives(lab: pd.DataFrame, pred_dir: Path) -> dict:
    """Descriptive (EVAL_PLAN limitation): positive labels at positions without an answered tooth (detected != "yes")
    in the given answers -- e.g. bridge pontics, removable prostheses -- which no version's per-tooth sentence can
    name."""
    answered = set()
    for p in pred_dir.glob("*_pred.json"):
        pred = json.loads(p.read_text())
        answered |= {(pred["case_id"], int(k[6:])) for k, t in (pred.get("teeth") or {}).items()
                     if isinstance(t, dict) and t.get("detected") == "yes"}
    pos = lab[lab["y"] == 1]
    out = {}
    for t in TYPES:
        x = pos[pos["finding_type"] == t]
        out[t] = {"positives": len(x), "at_unanswered_positions": int(sum((c, f) not in answered
                                                                          for c, f in zip(x["case_id"], x["fdi"])))}
    return out


def score(run: Path, versions: list[str], cases: list[str], lab: pd.DataFrame) -> dict:
    out = {}
    for v in versions:
        pr = predictions(run / v / "reports", cases)
        d = lab.merge(pr, on=["case_id", "fdi", "finding_type"], how="left", validate="one_to_one")
        if d["pred"].isna().any():
            raise ValueError(f"{v}: labelled positions without a prediction row")
        out[v] = d
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, help="folder with <version>/reports/<case>.txt")
    ap.add_argument("--cases", type=Path, help="case list (default <run>/cases.txt)")
    ap.add_argument("--role", required=True, choices=["test", "external_A", "dev"],
                    help="one split role per call: test and centre A are never pooled (EVAL_PLAN §2)")
    ap.add_argument("--splits", default=Path("configs/splits/v1/splits.csv"), type=Path)
    ap.add_argument("--versions", default="V1,V2,V3,V4,V5")
    ap.add_argument("--compare", default="V2:V3,V2:V4,V1:V2,V5:V4", help="A:B pairs, difference B - A")
    ap.add_argument("--answers", type=Path, help="answers for the descriptive count (default <run>/baseline/predictions)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    cases = [c for c in (a.cases or a.run / "cases.txt").read_text().split() if c]
    sp = pd.read_csv(a.splits)
    keep = set(sp.loc[sp["role"] == a.role, "case_id"])
    cases = [c for c in cases if c in keep]
    versions = a.versions.split(",")
    lab, info = labels(cases)
    scored = score(a.run, versions, cases, lab)
    info["missing_reports"] = {v: sorted(c for c in cases if not (a.run / v / "reports" / f"{c}.txt").is_file())
                               for v in versions}
    a.out.mkdir(parents=True, exist_ok=False)
    tables = []
    for v, d in scored.items():
        t = pooled(d)
        if not np.isfinite(t.loc[t["finding_type"] != "macro", "f1"]).all():
            print(f"WARNING {v}: a finding has no positive label and no prediction; macro-F1 averages fewer than five")
        tables.append(t.merge(per_case_f1(d), on="finding_type", how="left").assign(version=v))
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(a.out / "metrics.csv", index=False)
    # sensitivity and descriptive tables (DECISIONS 2026-12-16)
    kinds = prosthesis_types(cases)
    sens, by_type, peri = [], [], []
    for v, d in scored.items():
        c = crown_only(d, kinds)
        pr_, rc_, f1_ = prf(c["y"].to_numpy() == 1, c["pred"].to_numpy() == 1)
        sens.append({"version": v, "finding_type": "CrownOnly", "n": len(c), "positives": int((c["y"] == 1).sum()),
                     "predicted": int((c["pred"] == 1).sum()), "precision": pr_, "recall": rc_, "f1": f1_})
        by_type.append(hits_by_prosthesis_type(d, kinds).assign(version=v))
        peri.append(periapical_by_root_filling(d).assign(version=v))
    pd.DataFrame(sens).to_csv(a.out / "crown_only.csv", index=False)
    pd.concat(by_type, ignore_index=True).to_csv(a.out / "prosthetic_hits_by_type.csv", index=False)
    pd.concat(peri, ignore_index=True).to_csv(a.out / "periapical_by_root_filling.csv", index=False)
    co = lambda d: crown_only(d, kinds).assign(finding_type="ProstheticDevice")   # noqa: E731  (bootstrap keys)
    crown_cmp = [paired_bootstrap(co(scored[x]), co(scored[y])).query(
                 "finding_type == 'ProstheticDevice'").assign(finding_type="CrownOnly", a=x, b=y)
                 for x, y in (p.split(":") for p in a.compare.split(",")) if x in scored and y in scored]
    comps = []
    for pair in a.compare.split(","):
        x, y = pair.split(":")
        if x in scored and y in scored:
            comps.append(paired_bootstrap(scored[x], scored[y]).assign(a=x, b=y))
    cmp_df = pd.concat(comps + crown_cmp, ignore_index=True) if comps else pd.DataFrame()
    cmp_df.to_csv(a.out / "comparisons.csv", index=False)
    answers = a.answers or (a.run / "baseline" / "predictions")
    if answers.is_dir():
        info["positives_at_unanswered_positions"] = unanswered_positives(lab, answers)
    (a.out / "labels_info.json").write_text(json.dumps(info, indent=1))
    write_provenance(a.out, extra={"run": str(a.run), "role": a.role, "versions": versions, "labels": info,
                                   "seed": SEED, "n_boot": N_BOOT, "manifest": str(MANIFEST),
                                   "parse_run": str(PARSE_RUN), "readers": str(READERS)})
    print(json.dumps(info, indent=1))
    print(res[["version", "finding_type", "n", "positives", "predicted", "precision", "recall", "f1",
               "per_case_f1"]].round(3).to_string(index=False))
    if not cmp_df.empty:
        print(cmp_df.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
