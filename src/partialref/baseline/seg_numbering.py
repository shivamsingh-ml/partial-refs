"""Why do some test scans have low tooth Dice: wrong tooth NUMBER, a tooth labelled as something else (crown, bridge,
implant, jaw), or a tooth missed?

For each reference tooth (manual TF3 mask, V2V2R's output scheme, as in seg_eval.reference):
- ``correct``:    the predicted tooth label covering most of it is the same number (cover >= --min-cover);
- ``merged``:     another tooth number covers it, but that number is the correct label of its own reference tooth
                  (one predicted tooth bleeding over two) -- not a renumbering;
- ``renumbered``: another tooth number covers it and is not correct elsewhere; offset = positions along the jaw;
- ``other_label``: no tooth label reaches the cover; the label covering most of it is a non-tooth label
                  (1-10 jaw/canal/sinus/bridge/crown/implant, 50+ pulp/canals) -- e.g. crown vs tooth;
- ``missed``:     no tooth label reaches the cover and background covers most of it.
``top_label`` / ``top_frac``: the most frequent predicted label of any kind inside the reference tooth.
Predicted tooth labels that are not the covering label of any reference tooth are ``extra``; for each, the reference
label most frequent under it is recorded (e.g. a predicted tooth where the reference says crown, 9).
Positions are continuous across the midline (11 -> 0, 21 -> 1; same for 41/31), positive toward the patient's left.
Prints and writes labels and counts only.

    python -m partialref.baseline.seg_numbering --cases F056,P431 --tf3-dir <TF3> --tf4-dir <TF4> \\
        --pred-dir data/seg_eval/<run> --out results/seg/<run_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from partialref.baseline.seg_eval import reference, tf4_volume
from partialref.provenance import write_provenance

TEETH = [q * 10 + i for q in (1, 2, 3, 4) for i in range(1, 9)]


def position(fdi: int) -> int:
    """Continuous position along the jaw, positive toward the patient's left: 18..11 -> -7..0, 21..28 -> 1..8."""
    q, i = divmod(fdi, 10)
    return 1 - i if q in (1, 4) else i


def mirror(fdi: int) -> int:
    q, i = divmod(fdi, 10)
    return {1: 2, 2: 1, 3: 4, 4: 3}[q] * 10 + i


def _top(values: np.ndarray) -> tuple[int, float]:
    lab, cnt = np.unique(values, return_counts=True)
    k = int(np.argmax(cnt))
    return int(lab[k]), float(cnt[k] / values.size)


def classify(ref: np.ndarray, pred: np.ndarray, min_cover: float = 0.5) -> tuple[list[dict], list[dict]]:
    """Per reference tooth: covering tooth label, cover, top label of any kind, class. Plus extra predicted teeth."""
    rows = []
    tooth_set = np.array(TEETH)
    for t in TEETH:
        m = ref == t
        n = int(m.sum())
        if n == 0:
            continue
        pv = pred[m]
        lab, cnt = np.unique(pv, return_counts=True)
        dice_same = 2 * int((pv == t).sum()) / (n + int((pred == t).sum()))
        teeth_mask = np.isin(lab, tooth_set)
        if teeth_mask.any():
            k = int(np.argmax(np.where(teeth_mask, cnt, -1)))
            best, cover = int(lab[k]), float(cnt[k] / n)
        else:
            best, cover = 0, 0.0
        top, top_frac = _top(pv)
        rows.append({"ref_tooth": t, "pred_tooth": best, "cover": round(cover, 3), "top_label": top,
                     "top_frac": round(top_frac, 3), "dice_same_label": round(dice_same, 3)})
    correct = {r["ref_tooth"] for r in rows if r["pred_tooth"] == r["ref_tooth"] and r["cover"] >= min_cover}
    for r in rows:
        t, best, ok = r["ref_tooth"], r["pred_tooth"], r["cover"] >= min_cover
        if best == t and ok:
            cls = "correct"
        elif best and ok and best in correct:
            cls = "merged"
        elif best and ok:
            cls = "renumbered"
        elif r["top_label"] != 0:
            cls = "other_label"
        else:
            cls = "missed"
        same_jaw = bool(best) and (best // 10 in (1, 2)) == (t // 10 in (1, 2))
        r.update({"class": cls,
                  "offset": (position(best) - position(t)) if cls == "renumbered" and same_jaw else None,
                  "other_jaw": bool(cls == "renumbered" and not same_jaw),
                  "mirrored": bool(cls == "renumbered" and best == mirror(t))})
    covering = {r["pred_tooth"] for r in rows if r["pred_tooth"]}
    extra = []
    for p in sorted(({int(x) for x in np.unique(pred)} & set(TEETH)) - covering):
        under, frac = _top(ref[pred == p])
        extra.append({"pred_tooth": p, "pred_vox": int((pred == p).sum()), "ref_label_under": under,
                      "ref_frac": round(frac, 3)})
    return rows, extra


def run_case(case_id: str, tf3_dir: str, tf4_dir: str, pred_dir: str, min_cover: float) -> dict:
    try:
        ref, _ = reference(case_id, Path(tf3_dir), Path(tf4_dir))
        pimg = nib.load(str(Path(pred_dir) / f"{case_id}.nii.gz"))
        pred = np.asarray(pimg.dataobj).astype(np.int16)
        tf4 = nib.load(str(tf4_volume(case_id, Path(tf4_dir))))
        if pred.shape != ref.shape or not np.allclose(pimg.affine, tf4.affine, atol=1e-3):
            raise ValueError(f"prediction grid {pred.shape} differs from the TF4 volume {ref.shape}")
        rows, extra = classify(ref, pred, min_cover)
        return {"case_id": case_id, "teeth": rows, "extra": extra, "error": None}
    except Exception as e:                                                        # noqa: BLE001
        return {"case_id": case_id, "teeth": [], "extra": [], "error": f"{type(e).__name__}: {e}"[:300]}


def summarise(res: dict) -> dict:
    t = pd.DataFrame(res["teeth"])
    if t.empty:
        return {"case_id": res["case_id"], "error": res["error"]}
    c = t["class"].value_counts()
    offs = t.loc[t["class"] == "renumbered", "offset"].dropna().astype(int)
    other = t.loc[t["class"] == "other_label", "top_label"].astype(int)
    ex = pd.DataFrame(res["extra"])
    return {"case_id": res["case_id"], "ref_teeth": len(t),
            **{k: int(c.get(k, 0)) for k in ("correct", "merged", "renumbered", "other_label", "missed")},
            "other_jaw": int(t["other_jaw"].sum()), "mirrored": int(t["mirrored"].sum()),
            "offsets": dict(sorted(offs.value_counts().to_dict().items())) if len(offs) else {},
            "other_label_as": dict(sorted(other.value_counts().to_dict().items())) if len(other) else {},
            "extra": len(ex),
            "extra_on_ref_label": (dict(sorted(ex["ref_label_under"].value_counts().to_dict().items()))
                                   if len(ex) else {}),
            "mean_dice_same_label": round(float(t["dice_same_label"].mean()), 3), "error": res["error"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", required=True, help="comma-separated case ids")
    ap.add_argument("--tf3-dir", type=Path, required=True)
    ap.add_argument("--tf4-dir", type=Path, required=True)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--min-cover", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2)        # reference() holds ~3 GB per scan
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cases = [c for c in a.cases.split(",") if c]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run_case, cases, [str(a.tf3_dir)] * len(cases), [str(a.tf4_dir)] * len(cases),
                          [str(a.pred_dir)] * len(cases), [a.min_cover] * len(cases)))
    a.out.mkdir(parents=True, exist_ok=True)
    summ = [summarise(r) for r in res]
    pd.DataFrame(summ).to_csv(a.out / "numbering_summary.csv", index=False)
    pd.DataFrame([{"case_id": r["case_id"], **t} for r in res for t in r["teeth"]]).to_csv(a.out / "numbering_teeth.csv",
                                                                                            index=False)
    (a.out / "extra_teeth.json").write_text(json.dumps({r["case_id"]: r["extra"] for r in res}, indent=1))
    write_provenance(a.out, {"cases": cases, "pred_dir": str(a.pred_dir), "min_cover": a.min_cover})
    for s in summ:
        print(json.dumps(s))
    return 1 if any(r["error"] for r in res) else 0


if __name__ == "__main__":
    sys.exit(main())
