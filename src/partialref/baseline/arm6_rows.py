"""Rebuild check of the released V2V2R report model's training rows (arm 6) from V2V2R's project backup.

DECISIONS 2026-12-04 ("Training-row recipe of the released V2V2R report model (arm 6)"): the arm-6 rows were
built on 2026-08-16 by build_sft_targets.py (V2V2R e6d1216) with --include-arch --evidence-from
<evidence_27b_screened> --supervise maxilla_sinus_left.scope maxilla_sinus_right.scope --neg-cap 6.0 --seed 42
on payload_training_582. That file was overwritten on 2026-08-22 by a build with --allow-empty-evidence; V2V2R's
commit f0bfd0c states that this later file differs from the arm-6 file in visual_evidence ONLY. So:

- the later file (``--ref``, sft_targets.jsonl in the backup) is the reference for every field except
  visual_evidence;
- visual_evidence of the rebuild is checked by its counts (commit f0bfd0c: 20,878 tooth strings with prose,
  9,572 empty tooth strings, all 13,346 arch strings empty).

The backup has no images, and build_sft_targets.py drops a call whose images are all missing. ``stage`` therefore
builds a data root with V2V2R's schema and validate list (symlinks) and an EMPTY placeholder file for every image
path the reference rows use, i.e. the images that existed when the reference was built. The placeholders are only
tested for existence (and base64-encoded once, for the prompt-parity probe); no row content comes from them.
A call dropped for missing images that shares an image file with a kept call would come back; the row-count
comparison in ``check`` shows that if it happens.

    python -m partialref.baseline.arm6_rows stage --ref <sft_targets.jsonl> --backup <project_ToothFairy4> --root <dir>
    python -m partialref.baseline.arm6_rows check --ref <sft_targets.jsonl> --rebuilt <rows.jsonl> --out results/baseline/<run_id>
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

from partialref.provenance import sha256_file, write_provenance

EV = "visual_evidence"
# commit f0bfd0c of V2V2R (arm-6 rows): reported, not used as pass/fail thresholds
REPORTED = {"rows": 10801, "tooth_rows": 6567, "arch_rows": 4234,
            "tooth_ev_prose": 20878, "tooth_ev_empty": 9572, "arch_ev_empty": 13346}


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def strip_ev(o):
    """Drop every visual_evidence key at any depth."""
    if isinstance(o, dict):
        return {k: strip_ev(v) for k, v in o.items() if k != EV}
    if isinstance(o, list):
        return [strip_ev(v) for v in o]
    return o


def ev_values(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == EV:
                yield v
            else:
                yield from ev_values(v)


def row_key(r: dict) -> tuple:
    return (r["case_id"], r.get("fdi"), r.get("call_key"))


def is_arch(r: dict) -> bool:
    return "fdi" not in r


def stage(ref: Path, backup: Path, root: Path, schema: Path) -> dict:
    """``schema``: schema.json as committed at V2V2R e6d1216 (the backup's working-tree copy was edited on
    2026-08-31, after both builds, and does not match the payload's SCHEMA.sha256 pin)."""
    root.mkdir(parents=True, exist_ok=True)
    schema_dst = root / "schema/schema.json"
    schema_dst.parent.mkdir(parents=True, exist_ok=True)
    if schema_dst.exists() and schema_dst.read_bytes() != schema.read_bytes():
        sys.exit(f"[FAIL] {schema_dst} exists with other content")
    schema_dst.write_bytes(schema.read_bytes())
    links = {"dataset/validate/images": backup / "dataset/validate/images"}
    for rel, target in links.items():
        if not target.is_dir():
            sys.exit(f"[FAIL] missing in the backup extract: {target}")
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            if not (dst.is_symlink() and Path(os.readlink(dst)) == target):
                sys.exit(f"[FAIL] {dst} exists and is not a symlink to {target}")
        else:
            dst.symlink_to(target)
    paths = set()
    for r in read_rows(ref):
        for p in ((r.get("call") or {}).get("images") or {}).values():
            if p:
                paths.add(p)
    made = 0
    for p in sorted(paths):
        if Path(p).is_absolute() or ".." in Path(p).parts:
            sys.exit(f"[FAIL] image path not relative to the project root: {p}")
        f = root / p
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.touch()
            made += 1
    n_val = len(list((root / "dataset/validate/images").glob("*_0000.nii.gz")))
    info = {"image_paths": len(paths), "placeholders_made": made, "validate_cases": n_val,
            "schema_sha256": sha256_file(schema_dst)}
    print(f"[INFO] stage: {info}")
    return info


def check(ref: Path, rebuilt: Path) -> dict:
    a, b = read_rows(ref), read_rows(rebuilt)
    out: dict = {"rows_ref": len(a), "rows_rebuilt": len(b)}
    ka, kb = [row_key(r) for r in a], [row_key(r) for r in b]
    out["duplicate_keys_ref"] = len(ka) - len(set(ka))
    out["duplicate_keys_rebuilt"] = len(kb) - len(set(kb))
    out["same_row_order"] = ka == kb
    out["rows_only_in_ref"] = len(set(ka) - set(kb))
    out["rows_only_in_rebuilt"] = len(set(kb) - set(ka))
    # every field except visual_evidence, row by row (matched by key, in case the order differs)
    by_b = {row_key(r): r for r in b}
    diff_rows, diff_fields = 0, collections.Counter()
    for r in a:
        s = by_b.get(row_key(r))
        if s is None:
            continue
        bad = [k for k in sorted(set(r) | set(s)) if k not in ("supervised", "masked")
               and strip_ev(r.get(k)) != strip_ev(s.get(k))]
        # these two count the visual_evidence slots too: a prose string is supervised (weight 0.04), an empty one
        # is masked with reason "evidence". Outside that, they must agree.
        n_prose = sum(bool(str(v or "").strip()) for v in ev_values(s["target"]))
        n_prose -= sum(bool(str(v or "").strip()) for v in ev_values(r["target"]))
        if s.get("supervised", 0) - r.get("supervised", 0) != n_prose:
            bad.append("supervised")
        ma, mb = dict(r.get("masked") or {}), dict(s.get("masked") or {})
        if ma.pop("evidence", 0) - mb.pop("evidence", 0) != n_prose or ma != mb:
            bad.append("masked")
        diff_rows += bool(bad)
        diff_fields.update(bad)
    out["rows_differing_outside_visual_evidence"] = diff_rows
    out["fields_differing_outside_visual_evidence"] = dict(diff_fields)
    # visual_evidence in the rebuilt targets
    c = collections.Counter()
    for r in b:
        kind = "arch" if is_arch(r) else "tooth"
        c[f"{kind}_rows"] += 1
        for v in ev_values(r["target"]):
            c[f"{kind}_ev_{'prose' if str(v or '').strip() else 'empty'}"] += 1
    out["rebuilt_counts"] = {k: c.get(k, 0) for k in
                             ("tooth_rows", "arch_rows", "tooth_ev_prose", "tooth_ev_empty", "arch_ev_prose", "arch_ev_empty")}
    out["reported_by_v2v2r_f0bfd0c"] = REPORTED
    # the reference must carry no prose (it is the --allow-empty-evidence build)
    out["ref_ev_prose"] = sum(bool(str(v or "").strip()) for r in a for v in ev_values(r["target"]))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--ref", type=Path, required=True)
    s.add_argument("--backup", type=Path, required=True, help="the backup's project_ToothFairy4 directory")
    s.add_argument("--root", type=Path, required=True, help="data root to create (outside the repo)")
    s.add_argument("--schema", type=Path, required=True, help="schema.json as committed at V2V2R e6d1216")
    c = sub.add_parser("check")
    c.add_argument("--ref", type=Path, required=True)
    c.add_argument("--rebuilt", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "stage":
        stage(a.ref, a.backup.resolve(), a.root, a.schema)
        return 0
    res = check(a.ref, a.rebuilt)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))
    write_provenance(a.out, {"ref": str(a.ref), "ref_sha256": sha256_file(a.ref),
                             "rebuilt": str(a.rebuilt), "rebuilt_sha256": sha256_file(a.rebuilt)})
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
