"""Step 4 change B: which finding types does at least one report author of each development case write about?

An author "does not write about" a type when the reader profiles flag them silent for it: rate_hi < 0.10 with at
least --min-n partner mentions (the same rule as the per-tooth classifier's labels, partialref.perception.
tooth_classifier.silent_authors). Authors come from the report manifest (report_x); a case's coverage is the union
over its reports. Output: {case_id: [types]} for build_sft_targets.py --covered-types. Development cases only.

    python -m partialref.system.reader_coverage --manifest results/manifest/<run> --readers results/propensity/<run> \\
        --splits configs/splits/v1/splits.csv --out data/system/covered_types.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from partialref.perception.tooth_classifier import _author, silent_authors


def coverage(reps: pd.DataFrame, profiles: pd.DataFrame, cases: list[str], min_n: int) -> dict[str, list[str]]:
    """reps: case_id, report_x (author). Every case in `cases` gets an entry (empty if it has no report)."""
    types = sorted(profiles["finding_type"].unique())
    silent = silent_authors(profiles, min_n)
    out: dict[str, set[str]] = {c: set() for c in cases}
    for c, a in reps[reps["case_id"].isin(set(cases))][["case_id", "report_x"]].itertuples(index=False):
        out[c] |= {t for t in types if (c[0], _author(a), t) not in silent}
    return {c: sorted(v) for c, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--readers", required=True, type=Path)
    ap.add_argument("--splits", required=True, type=Path)
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    sp = pd.read_csv(a.splits)
    cases = sorted(sp.loc[sp["role"] == "dev", "case_id"])
    reps = pd.read_parquet(a.manifest / "reports.parquet")
    reps = reps[(reps["lang"] == "en") & reps["case_id"].isin(set(cases))]
    cov = coverage(reps, pd.read_csv(a.readers / "profiles.csv"), cases, a.min_n)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cov, indent=1))
    types = sorted({t for v in cov.values() for t in v})
    summ = {"cases": len(cov), "cases_without_report": sum(not v for v in cov.values()),
            "cases_not_covered_by_type": {t: sum(t not in v for v in cov.values()) for t in types}}
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
