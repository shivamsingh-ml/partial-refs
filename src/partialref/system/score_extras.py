"""Step 5 secondary scores (reports/EVAL_PLAN.md §4, locked 2026-12-16): corrected precision (item 3, test only),
crowns against the reference outlines (item 4, test only) and the descriptive breakdowns (by centre within the
test set; single- vs double-read cases). Same labels and predictions as partialref.system.score_final.

Corrected precision (partialref.metrics.corrected, HANDOFF §2.2): a predicted finding at a labelled position that no
counted report mentions is credited with q0 = P(present | none of the position's n counted reports mentions it),
from the finding's prevalence p and reporting propensity pi, fitted per finding by maximum likelihood (phi = 0,
partialref.propensity.mle) on the development cases with the same reader rule as the labels. n = the case's reports
by authors who write about the type (the reports that make the position a labelled negative). Known bias (DECISIONS
2026-11-11, T4): the estimator under-credits a system with skill, most for rare findings, so it is conservative
for the more accurate version. p is fitted over all 32 positions (EVAL_PLAN §3), teeth outside the scan included.
A fit that is not identifiable or did not converge gives NaN, not a number. Centre A authors have no reporting profile, so the plan restricts it to the test set.

Crowns against the outlines: truth per tooth = the share of the voxels around the tooth's crown end that carry the
outlines' crown or bridge label (tooth_features `prosthetic_label_near_crown`, reference outlines) above a cut-off;
the cut-off is chosen on development teeth only (best F1 against the development report labels for "prosthesis
at the tooth", fixed candidate list, ties to the lowest), before the test features are read. The development
features carry the 11 label fixes of configs/seg/label_fixes_v1.json; the test outlines were never inspected and
are used as released (no fixes), so the cut-off comes from slightly cleaner outlines than it is applied to. Unit: test teeth present in the outlines
(FDI 11-48), all test cases (a case without a usable report still has outlines). Prediction: the version's
crown sentence, as in the primary scoring.

    python -m partialref.system.score_extras --run data/final/<run> --role test --test-features <tooth_features run> \\
        --out results/final/<run>/extras-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from partialref.metrics.corrected import corrected_precision, p_present_given_unmentioned
from partialref.perception.tooth_classifier import EXCLUDE, TYPES, _author, silent_authors
from partialref.propensity.agreement import select_reports
from partialref.propensity.mle import fit_mle
from partialref.provenance import write_provenance
from partialref.system.score_final import (
    MANIFEST,
    N_BOOT,
    PARSE_RUN,
    POSITIONS,
    READERS,
    SEED,
    labels,
    paired_bootstrap,
    pooled,
    predictions,
    prf,
    score,
)

DEV_FEATURES = Path("results/perception/20261117-1210-ba799a2-tooth-features-dense-fixed")   # reference outlines, dev
CUTOFFS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20)     # "share > cut-off"; fixed before any test feature is read


def _reports(cases: list[str], manifest: Path = MANIFEST, parse_run: Path = PARSE_RUN) -> pd.DataFrame:
    reps, bad = select_reports(manifest, parse_run, "en", "PFSA", EXCLUDE)
    bad_cases = {c for c, _ in bad}
    return reps[reps["case_id"].isin(set(cases)) & ~reps["case_id"].isin(bad_cases)][
        ["case_id", "report_id", "report_x"]]


def counts_from(reps: pd.DataFrame, inst: pd.DataFrame, silent: set) -> pd.DataFrame:
    """case_id, fdi, finding_type, n, k for every position of every case with at least one counted report:
    n = reports by authors who write about the type, k = how many of them mention it at the tooth. Mirrors
    partialref.perception.tooth_classifier.tooth_labels (y = 1 iff k >= 1; labelled iff n >= 1)."""
    r = reps.assign(author=reps["report_x"].map(_author), centre=reps["case_id"].str[0])
    ment = inst[inst["finding_type"].isin(TYPES)][["case_id", "report_id", "finding_type", "slot"]].drop_duplicates()
    ment = ment[ment["slot"].astype(str).str.fullmatch(r"\d\d")].assign(fdi=lambda x: x["slot"].astype(int))
    ment = ment.merge(r[["case_id", "report_id", "author", "centre"]], on=["case_id", "report_id"])
    rows = []
    for t in TYPES:
        ok = r.loc[np.array([(c, a, t) not in silent for c, a in zip(r["centre"], r["author"])], dtype=bool)]
        n_by_case = ok.groupby("case_id")["report_id"].nunique()
        m = ment[ment["finding_type"] == t]
        m = m.loc[np.array([(c, a, t) not in silent for c, a in zip(m["centre"], m["author"])], dtype=bool)]
        k = m.groupby(["case_id", "fdi"])["report_id"].nunique().to_dict()
        rows += [(c, f, t, int(n), int(k.get((c, f), 0))) for c, n in n_by_case.items() for f in POSITIONS]
    return pd.DataFrame(rows, columns=["case_id", "fdi", "finding_type", "n", "k"])


def position_counts(cases: list[str], readers: Path = READERS, parse_run: Path = PARSE_RUN,
                    min_n: int = 10) -> pd.DataFrame:
    reps = _reports(cases, parse_run=parse_run)
    inst = pd.read_parquet(parse_run / "instances_en.parquet")
    inst = inst[inst["case_id"].isin(set(reps["case_id"]))]
    silent = silent_authors(pd.read_csv(readers / "profiles.csv"), min_n)
    return counts_from(reps, inst, silent)


def fit_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Per finding: p, pi (phi = 0) by maximum likelihood over all positions (n = 1 positions inform p only)."""
    rows = []
    for t in TYPES:
        x = counts[counts["finding_type"] == t]
        f = fit_mle(x["n"].to_numpy(), x["k"].to_numpy())
        rows.append({"finding_type": t, "p": f.p, "pi": f.pi, "positions": len(x),
                     "positions_n2": int((x["n"] >= 2).sum()), "identifiable": f.identifiable,
                     "converged": f.converged})
    return pd.DataFrame(rows)


def corrected_table(d: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """d: case_id, fdi, finding_type, y, pred, n. Per finding: raw and corrected precision."""
    rt = rates.set_index("finding_type")
    rows = []
    for t in TYPES:
        x = d[d["finding_type"] == t]
        y, p = x["y"].to_numpy() == 1, x["pred"].to_numpy() == 1
        q0 = p_present_given_unmentioned(rt.at[t, "p"], rt.at[t, "pi"], x["n"].to_numpy()[p & ~y])
        tp, q = int((y & p).sum()), float(np.sum(q0))
        usable = bool(rt.at[t, "identifiable"]) and bool(rt.at[t, "converged"]) if "identifiable" in rt else True
        rows.append({"finding_type": t, "predicted": int(p.sum()), "matched": tp, "unmatched": int((p & ~y).sum()),
                     "q0_sum": q, "precision_raw": tp / p.sum() if p.sum() else np.nan,
                     "precision_corrected": corrected_precision(tp, q, int(p.sum())) if usable else np.nan})
    return pd.DataFrame(rows)


def breakdowns(d: pd.DataFrame, n_reports: dict[str, int]) -> pd.DataFrame:
    """Pooled P/R/F1 per centre (first letter of the case ID) and per single- / multi-read case."""
    out = []
    groups = {"centre": d["case_id"].str[0],
              "reads": d["case_id"].map(lambda c: "single" if n_reports.get(c, 0) == 1 else "multi")}
    for name, key in groups.items():
        for g, x in d.groupby(key):
            out.append(pooled(x).assign(breakdown=name, group=g, cases=x["case_id"].nunique()))
    return pd.concat(out, ignore_index=True)


def choose_cutoff(dev_feats: pd.DataFrame, dev_lab: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Cut-off on the outlines' crown/bridge share with the best F1 against the development labels for
    ProstheticDevice (teeth present in the outlines and labelled)."""
    lab = dev_lab[dev_lab["finding_type"] == "ProstheticDevice"][["case_id", "fdi", "y"]]
    f = dev_feats[dev_feats["error"].isna()] if "error" in dev_feats.columns else dev_feats
    if f.duplicated(["case_id", "fdi_report"]).any():
        raise ValueError("development outline features: duplicate tooth rows")
    x = f.rename(columns={"fdi_report": "fdi"}).merge(lab, on=["case_id", "fdi"], how="inner")
    rows = []
    for c in CUTOFFS:
        pr, rc, f1 = prf(x["y"].to_numpy() == 1, (x["prosthetic_label_near_crown"] > c).to_numpy())
        rows.append({"cutoff": c, "teeth": len(x), "precision": pr, "recall": rc, "f1": f1})
    tab = pd.DataFrame(rows)
    return float(tab.loc[tab["f1"].idxmax(), "cutoff"]), tab


def outline_truth(feats: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """case_id, fdi, finding_type (ProstheticDevice, for the bootstrap keys), y from the outlines."""
    f = feats[feats["fdi_report"].isin(POSITIONS)]
    if "error" in f.columns:
        f = f[f["error"].isna()]
    if f.duplicated(["case_id", "fdi_report"]).any():
        raise ValueError("outline features: duplicate tooth rows")
    return pd.DataFrame({"case_id": f["case_id"].to_numpy(), "fdi": f["fdi_report"].astype(int).to_numpy(),
                         "finding_type": "ProstheticDevice",
                         "y": (f["prosthetic_label_near_crown"] > cutoff).astype(int).to_numpy()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--role", required=True, choices=["test", "external_A"])
    ap.add_argument("--splits", default=Path("configs/splits/v1/splits.csv"), type=Path)
    ap.add_argument("--versions", default="V1,V2,V3,V4,V5")
    ap.add_argument("--compare", default="V2:V3,V2:V4,V1:V2,V5:V4")
    ap.add_argument("--test-features", type=Path, help="tooth_features run on the test set's reference outlines "
                    "(required for --role test)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.role == "test" and a.test_features is None:
        ap.error("--role test needs --test-features")
    sp = pd.read_csv(a.splits)
    keep = set(sp.loc[sp["role"] == a.role, "case_id"])
    cases = [c for c in (a.run / "cases.txt").read_text().split() if c in keep]
    versions = a.versions.split(",")
    pairs = [p.split(":") for p in a.compare.split(",")]
    if not any(x in versions and y in versions for x, y in pairs):
        ap.error("no --compare pair within --versions")
    lab, _info = labels(cases)
    scored = score(a.run, versions, cases, lab)
    a.out.mkdir(parents=True, exist_ok=False)
    prov = {"run": str(a.run), "role": a.role, "versions": versions, "seed": SEED, "n_boot": N_BOOT}

    # breakdowns (both roles)
    n_reports = _reports(cases).groupby("case_id")["report_id"].nunique().to_dict()
    pd.concat([breakdowns(d, n_reports).assign(version=v) for v, d in scored.items()],
              ignore_index=True).to_csv(a.out / "breakdowns.csv", index=False)

    if a.role == "test":
        # corrected precision
        dev = sorted(sp.loc[sp["role"] == "dev", "case_id"])
        rates = fit_rates(position_counts(dev))
        rates.to_csv(a.out / "dev_rates.csv", index=False)
        cnt = position_counts(cases)
        chk = cnt.merge(lab, on=["case_id", "fdi", "finding_type"], how="right", validate="one_to_one")
        if chk["n"].isna().any() or ((chk["k"] >= 1).astype(int) != chk["y"]).any():
            raise ValueError("position counts disagree with the labels")
        corr = []
        for v, d in scored.items():
            dd = d.merge(cnt[["case_id", "fdi", "finding_type", "n"]], on=["case_id", "fdi", "finding_type"])
            corr.append(corrected_table(dd, rates).assign(version=v))
        pd.concat(corr, ignore_index=True).to_csv(a.out / "corrected_precision.csv", index=False)

        # crowns against the outlines
        dev_feats = pd.read_parquet(DEV_FEATURES / "tooth_features.parquet")
        cutoff, cut_tab = choose_cutoff(dev_feats, labels(dev)[0])
        cut_tab.to_csv(a.out / "outline_cutoff_dev.csv", index=False)
        feats = pd.read_parquet(a.test_features / "tooth_features.parquet")
        errors = json.loads((a.test_features / "summary.json").read_text()).get("case_errors", [])
        if errors:
            raise SystemExit(f"test outline features have case errors: {errors}")
        truth = outline_truth(feats[feats["case_id"].isin(set(cases))], cutoff)
        missing = sorted(set(cases) - set(truth["case_id"]))
        rows, by_v = [], {}
        for v in versions:
            pr = predictions(a.run / v / "reports", cases)
            pr = pr[pr["finding_type"] == "ProstheticDevice"]
            d = truth.merge(pr, on=["case_id", "fdi", "finding_type"], how="left", validate="one_to_one")
            if d["pred"].isna().any():
                raise ValueError(f"{v}: outline teeth without a prediction row")
            by_v[v] = d
            p_, r_, f_ = prf(d["y"].to_numpy() == 1, d["pred"].to_numpy() == 1)
            rows.append({"version": v, "teeth": len(d), "positives": int(d["y"].sum()),
                         "predicted": int(d["pred"].sum()), "precision": p_, "recall": r_, "f1": f_})
        pd.DataFrame(rows).to_csv(a.out / "outline_crowns.csv", index=False)
        cmp_ = [paired_bootstrap(by_v[x], by_v[y]).query("finding_type == 'ProstheticDevice'")
                .assign(finding_type="OutlineCrown", a=x, b=y) for x, y in pairs if x in by_v and y in by_v]
        pd.concat(cmp_, ignore_index=True).to_csv(a.out / "outline_crowns_comparisons.csv", index=False)
        prov.update({"dev_features": str(DEV_FEATURES), "test_features": str(a.test_features), "cutoff": cutoff,
                     "cases_without_outline_features": missing})
        print(rates.round(3).to_string(index=False))
        print(pd.concat(corr).round(3).to_string(index=False))
        print(cut_tab.round(3).to_string(index=False))
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        print(pd.concat(cmp_).round(3).to_string(index=False))
    write_provenance(a.out, extra=prov)
    print(json.dumps({k: v for k, v in prov.items() if k != "versions"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
