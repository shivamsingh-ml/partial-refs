"""Step 5 inputs (reports/EVAL_PLAN.md): one qa_pairs.jsonl for the held-out cases (locked test set + centre A) with
image paths relative to the questions folder (as the training rows' payload), a facts folder for postprocess_pred
--facts-dir, and the classifier score table for VQA_TOOTH_SCORES (our system's prompt) and VQA_FINAL_SCORES (the
classifier decides). Scans and model outputs only: no report, label or answer key of a held-out case is read.

    python -m partialref.system.heldout_inputs --questions data/v2v2r_questions/<run>-heldout \\
        --scores results/perception/<clf run>/scores.parquet --splits configs/splits/v1/splits.csv \\
        --roles test,external_A --out data/system_inputs/<name> --results results/system/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from partialref.baseline.v2v2r_rows import rewrite_images
from partialref.provenance import write_provenance
from partialref.system.tooth_score_rows import score_table


def build(questions: Path, scores: pd.DataFrame, cases: list[str], out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    facts = out / "facts"
    facts.mkdir(exist_ok=True)
    missing_q, missing_facts, n_img, imaged = [], [], 0, set()
    with open(out / "qa_pairs.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            q = questions / c / "qa_pairs.jsonl"
            if not q.is_file():
                missing_q.append(c)
                continue
            for line in q.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("case_id") != c:
                        raise ValueError(f"{q}: record for {rec.get('case_id')}")
                    n_img += rewrite_images(rec, c, questions)
                    imaged |= {(c, k.removeprefix("tooth_")) for k, call in (rec.get("dental_elements") or {}).items()
                               if any((call or {}).get("images", {}).values())}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fp = questions / c / "facts" / f"{c}.json"
            if fp.is_file():
                link = facts / f"{c}.json"
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(fp.resolve())
            else:
                missing_facts.append(c)
    s = scores[scores["case_id"].isin(set(cases))]
    src = sorted(set(s["source"]))
    if src != ["all_dev"]:
        raise SystemExit(f"held-out teeth must be scored by the all-development model, got {src}")
    table = score_table(s, set(cases))
    (out / "tooth_scores.json").write_text(json.dumps(table))
    info = {"cases": len(cases), "with_questions": len(cases) - len(missing_q), "missing_questions": missing_q,
            "missing_facts": missing_facts, "images": n_img, "cases_with_scores": len(table),
            "scored_teeth": sum(len(v) for v in table.values()),
            "imaged_teeth": len(imaged),
            "imaged_without_score": sorted(f"{c}:{f}" for c, f in imaged if f not in table.get(c, {}))}
    if missing_q or missing_facts or info["imaged_without_score"]:
        raise SystemExit(f"incomplete inputs: {json.dumps(info)}")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, type=Path)
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--splits", required=True, type=Path)
    ap.add_argument("--roles", default="test,external_A")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    a = ap.parse_args(argv)
    sp = pd.read_csv(a.splits)
    cases = sorted(sp.loc[sp["role"].isin(a.roles.split(",")), "case_id"])
    info = build(a.questions, pd.read_parquet(a.scores), cases, a.out)
    (a.out / "cases.txt").write_text("\n".join(cases) + "\n")
    a.results.mkdir(parents=True, exist_ok=False)
    (a.results / "inputs.json").write_text(json.dumps(info, indent=1))
    write_provenance(a.results, extra={**info, "questions": str(a.questions), "scores": str(a.scores),
                                       "roles": a.roles, "out": str(a.out)})
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
