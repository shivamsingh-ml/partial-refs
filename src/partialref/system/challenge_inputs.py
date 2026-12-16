"""Reference folder for the challenge metrics (reports/EVAL_PLAN.md §4 item 7): <out>/<case>_<i>.txt, i = 1, 2, ...
in V2V2R's order (external/odin2026/vqa/code/split_dataset_v03.py: English reports of the release, sorted on the numbers
in the file name, e.g. cbct_14_432 before cbct_30_1531). The official scorer judges RadFact against <case>_1.txt only
and, without --multi-reference (as in V2V2R's evaluation runs), BLEU-4/METEOR too. Report text is copied, never
printed; the folder lives under data/ (not in git).

--rank 2 (analysis added after the primary results, DECISIONS 2026-12-16): the case's SECOND report in that order is
written as <case>_1.txt, only for cases with at least two reports, so the scorer judges against the other reader.

    python -m partialref.system.challenge_inputs --tf4-dir <ToothFairy4> --cases <run>/cases.txt --out <run>/references
    python -m partialref.system.challenge_inputs ... --rank 2 --out <run>/references_r2
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

NUM_RE = re.compile(r"\d+")


def report_sort_key(p: Path):
    """Same key as split_dataset_v03.report_sort_key."""
    return ([int(n) for n in NUM_RE.findall(p.stem)], p.name)


def build_references(tf4_dir: Path, cases: list[str], out: Path, rank: int = 1) -> dict:
    if rank not in (1, 2):
        raise ValueError("rank must be 1 or 2")
    out.mkdir(parents=True, exist_ok=False)
    mapping, missing = {}, []
    for c in cases:
        reps = sorted((tf4_dir / c / "reports_en").glob("*.txt"), key=report_sort_key)
        if len(reps) < rank:
            missing.append(c)
            continue
        if rank == 2:       # the other reader first; the scorer reads <case>_1.txt
            reps = [reps[1]]
        for i, src in enumerate(reps, start=1):
            shutil.copyfile(src, out / f"{c}_{i}.txt")
            mapping[f"{c}_{i}.txt"] = src.name
    info = {"rank": rank, "cases": len(cases), "cases_without_reports": missing, "files": len(mapping),
            "cases_with_2plus": sum(1 for c in cases if (out / f"{c}_2.txt").exists()), "mapping": mapping}
    (out.parent / f"{out.name}_manifest.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tf4-dir", required=True, type=Path)
    ap.add_argument("--cases", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rank", type=int, default=1, choices=[1, 2])
    a = ap.parse_args(argv)
    info = build_references(a.tf4_dir, [c for c in a.cases.read_text().split() if c], a.out, a.rank)
    print(json.dumps({k: v for k, v in info.items() if k != "mapping"}))
    if info["cases_without_reports"] and a.rank == 1:
        print("cases without English reports:", info["cases_without_reports"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
