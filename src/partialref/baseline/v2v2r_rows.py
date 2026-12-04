"""Baseline training rows, step 2: assemble the per-case questions of step 1 into one payload for V2V2R's
build_sft_targets.py (DECISIONS 2026-12-04, "Baseline training rows for our development cases: inputs").

``assemble``
- payload: one qa_pairs.jsonl record per development case from jobs/v2v2r_questions.sbatch output, image paths
  rewritten from the deleted temp dir (``.../out/images/<file>``) to ``<case>/images/<file>`` (relative to the
  questions folder, which build_sft_targets.py gets as VQA_SFT_ROOT); every rewritten image must exist;
- SCHEMA.sha256 beside the payload = sha256 of the schema the questions were built with, so build_sft_targets.py
  checks payload/schema agreement as in V2V2R's build;
- answers: ``gt/<case>_gt.json`` symlinks to V2V2R's August answers, training folder first (ground_truth_human),
  else validation folder (V2V2R's 22 validation cases among ours). A case with no answer file is listed and left
  out by build_sft_targets.py (``no_gt_file``).

``count``: rows, cases and visual_evidence (prose / empty) of a built row file, by group (as arm 6 / no prose /
V2V2R validation case).

    python -m partialref.baseline.v2v2r_rows assemble --questions <dir> --gt-train <dir> --gt-val <dir> \\
        --schema <schema.json> --out <dir>
    python -m partialref.baseline.v2v2r_rows count --rows <rows.jsonl> --gt-dir <out>/gt --out results/baseline/<run>
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

from partialref.baseline.arm6_rows import ev_values, is_arch
from partialref.provenance import sha256_file, write_provenance

MARK = "/out/images/"


def dev_cases(splits: Path) -> list[str]:
    return sorted(r["case_id"] for r in csv.DictReader(open(splits)) if r["role"] == "dev")


def rewrite_images(rec: dict, case: str, questions: Path) -> int:
    """Rewrite every image path of one qa_pairs record in place; return the number rewritten."""
    n = 0
    for group in ("global", "dental_elements"):
        for call in (rec.get(group) or {}).values():
            imgs = call.get("images") or {}
            for k, v in list(imgs.items()):
                if not v:
                    continue
                if MARK not in v:
                    raise ValueError(f"{case}: image path without {MARK!r}: {v}")
                new = f"{case}/images/{v.split(MARK, 1)[1]}"
                if not (questions / new).is_file():
                    raise FileNotFoundError(f"{case}: rewritten image missing: {questions / new}")
                imgs[k] = new
                n += 1
    return n


def assemble(questions: Path, cases: list[str], gt_train: Path, gt_val: Path, schema: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    gt_dir = out / "gt"
    gt_dir.mkdir(exist_ok=True)
    info = collections.Counter()
    missing_q, missing_gt, gt_source = [], [], {}
    with open(out / "qa_pairs.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            q = questions / c / "qa_pairs.jsonl"
            if not q.is_file():
                missing_q.append(c)
                continue
            lines = [ln for ln in q.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(lines) != 1:
                raise ValueError(f"{c}: expected one qa_pairs record, found {len(lines)}")
            rec = json.loads(lines[0])
            if rec.get("case_id") != c:
                raise ValueError(f"{c}: qa_pairs case_id is {rec.get('case_id')!r}")
            info["images_rewritten"] += rewrite_images(rec, c, questions)
            f.write(json.dumps(rec) + "\n")
            info["payload_cases"] += 1
            for src_name, src in (("train", gt_train), ("val", gt_val)):
                g = src / f"{c}_gt.json"
                if g.is_file():
                    link = gt_dir / g.name
                    if link.is_symlink() or link.exists():
                        link.unlink()
                    link.symlink_to(g.resolve())
                    gt_source[c] = src_name
                    break
            else:
                missing_gt.append(c)
    (out / "SCHEMA.sha256").write_text(f"{sha256_file(schema)}  {schema.name}\n")
    res = {**info, "cases_requested": len(cases), "missing_questions": missing_q, "missing_gt": missing_gt,
           "gt_from_train": sum(v == "train" for v in gt_source.values()),
           "gt_from_val": sorted(c for c, v in gt_source.items() if v == "val")}
    (out / "assemble.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}))
    return res


def count(rows: Path, gt_dir: Path, evidence: Path) -> dict:
    """Counts by group: 'val' = answers from V2V2R's validation folder; 'no_prose' = no screened teacher file;
    'as_arm6' = the rest."""
    val = {p.name[:-len("_gt.json")] for p in gt_dir.glob("*_gt.json")
           if "/validate/" in str(p.resolve())}
    has_ev = {p.name.split("_pred.json")[0] for p in evidence.glob("*_pred.json")}
    c = collections.defaultdict(collections.Counter)
    cases = collections.defaultdict(set)
    with open(rows, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cid = r["case_id"]
            g = "val" if cid in val else ("as_arm6" if cid in has_ev else "no_prose")
            kind = "arch" if is_arch(r) else "tooth"
            cases[g].add(cid)
            c[g][f"{kind}_rows"] += 1
            for v in ev_values(r["target"]):
                c[g][f"{kind}_ev_{'prose' if str(v or '').strip() else 'empty'}"] += 1
    out = {g: {"cases": len(cases[g]), **dict(c[g])} for g in sorted(c)}
    out["total"] = {"cases": sum(len(s) for s in cases.values()),
                    "rows": sum(v for g in c.values() for k, v in g.items() if k.endswith("_rows"))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("assemble")
    a.add_argument("--questions", type=Path, required=True)
    a.add_argument("--splits", type=Path, default=Path("configs/splits/v1/splits.csv"))
    a.add_argument("--gt-train", type=Path, required=True)
    a.add_argument("--gt-val", type=Path, required=True)
    a.add_argument("--schema", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("count")
    c.add_argument("--rows", type=Path, required=True)
    c.add_argument("--gt-dir", type=Path, required=True)
    c.add_argument("--evidence", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "assemble":
        res = assemble(args.questions, dev_cases(args.splits), args.gt_train, args.gt_val, args.schema, args.out)
        return 1 if res["missing_questions"] else 0
    res = count(args.rows, args.gt_dir, args.evidence)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(res, indent=1))
    write_provenance(args.out, {"rows": str(args.rows), "rows_sha256": sha256_file(args.rows),
                                "gt_dir": str(args.gt_dir), "evidence": str(args.evidence)})
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
