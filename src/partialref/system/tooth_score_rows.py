"""Step 4 change A for the training rows: put the per-tooth classifier's probabilities into each tooth row's call
entry (row["call"]["tooth_scores"] = {finding type: p}), which run_vqa_inference.build_call_prompt renders as the
PER-TOOTH CLASSIFIER block. Development scores are out of fold (partialref.perception.tooth_classifier
--score-all). A tooth without a score (the classifier found no measurable tooth there) keeps the submitted prompt.

    python -m partialref.system.tooth_score_rows --rows R.jsonl --scores results/perception/<run>/scores.parquet \\
        --out R_scored.jsonl
    python -m partialref.system.tooth_score_rows --scores ... --cases-json out.json --cases test,external_A \\
        --splits configs/splits/v1/splits.csv       # inference table for VQA_TOOTH_SCORES
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

TYPES = ["ConservativeRestoration", "ProstheticDevice", "EndodonticTreatment", "PeriapicalLesion", "Caries"]


def score_table(scores: pd.DataFrame, cases: set[str] | None = None) -> dict[str, dict[str, dict[str, float]]]:
    """{case_id: {"fdi": {type: p}}}, teeth with all five types only."""
    s = scores if cases is None else scores[scores["case_id"].isin(cases)]
    if s.duplicated(["case_id", "fdi_report", "finding_type"]).any():
        raise ValueError("duplicate (case, tooth, type) in scores")
    w = s.pivot(index=["case_id", "fdi_report"], columns="finding_type", values="p")
    w = w.dropna(subset=[t for t in TYPES if t in w.columns])
    if set(TYPES) - set(w.columns):
        raise ValueError(f"scores without {sorted(set(TYPES) - set(w.columns))}")
    out: dict = {}
    for (c, f), r in w[TYPES].iterrows():
        out.setdefault(c, {})[str(int(f))] = {t: round(float(r[t]), 4) for t in TYPES}
    return out


def score_rows(rows: list[dict], table: dict) -> dict:
    """Adds row["call"]["tooth_scores"] in place to tooth rows that have a score; returns counts."""
    n = {"tooth_rows": 0, "scored": 0, "arch_rows": 0}
    for r in rows:
        if r.get("kind") == "arch" or "fdi" not in r:
            n["arch_rows"] += 1
            continue
        n["tooth_rows"] += 1
        sc = table.get(r["case_id"], {}).get(str(r["fdi"]))
        if sc is not None:
            r["call"]["tooth_scores"] = sc
            n["scored"] += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cases-json", type=Path, help="write the inference table instead of scoring rows")
    ap.add_argument("--cases", default="", help="with --cases-json: split roles to include, e.g. test,external_A")
    ap.add_argument("--splits", type=Path)
    a = ap.parse_args(argv)
    scores = pd.read_parquet(a.scores)
    if a.cases_json:
        sp = pd.read_csv(a.splits)
        cases = set(sp.loc[sp["role"].isin(a.cases.split(",")), "case_id"])
        t = score_table(scores, cases)
        a.cases_json.write_text(json.dumps(t))
        print(json.dumps({"cases": len(t), "teeth": sum(len(v) for v in t.values())}))
        return 0
    rows = [json.loads(l) for l in a.rows.open()]
    n = score_rows(rows, score_table(scores, {r["case_id"] for r in rows}))
    with a.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
