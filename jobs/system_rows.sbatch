#!/usr/bin/env bash
#SBATCH --job-name=pr-system-rows
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Step 4.3 (reports/STEP4_DESIGN.md; DECISIONS 2026-12-11): training rows of OUR system. Same inputs and arm-6 recipe
# as the baseline rows (jobs/v2v2r_rows.sbatch: questions, V2V2R's August answers, screened teacher prose), plus
#   B  --covered-types (reader coverage, partialref.system.reader_coverage): absent labels of finding types no report
#      author of the case writes about are masked ('unread')
#   A  the per-tooth classifier's out-of-fold probabilities in each tooth row (partialref.system.tooth_score_rows)
# on the development cases minus fold 0, which is held back to choose the thresholds (D4.2; fold 0 by rule).
# Row files: sft_targets_noB.jsonl (baseline recipe, same cases: reference for the counts only),
# sft_targets_B.jsonl (B only: the ablation "B + C without A", D4.4) and sft_targets.jsonl (A + B).
# Counts against the baseline rows of the same cases go to results/system/; rows stay in data/ (gitignored).
#   sbatch jobs/system_rows.sbatch
set -euo pipefail
source /msc/home/ssingh54/partial-refs/jobs/env.sh
cd "$PROJECT_DIR"
BACKUP=${BACKUP:-$HOME/TF4_Chen_Backup}
P=$BACKUP/extract/project_ToothFairy4
Q=$PROJECT_DIR/data/v2v2r_questions/ours-a7036317a084
BASE=$PROJECT_DIR/data/v2v2r_rows/ours-a7036317a084                   # assembled qa_pairs + gt, baseline rows
OUT=$PROJECT_DIR/data/system_rows/ours-a7036317a084-fold0out
SCHEMA=$PROJECT_DIR/external/odin2026/vqa/schema/schema.json
EVID=$P/outputs/training_results/vsft_pool_training/evidence_27b_screened
SCORES=$PROJECT_DIR/results/perception/20261211-1557-0cf78b2-tooth-classifier-seg/scores.parquet
SPLITS=configs/splits/v1/splits.csv
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs external configs)" ] && echo "-dirty" || true)
RUN=$(python -c "from partialref.provenance import make_run_id; print(make_run_id('system-rows-${SLURM_JOB_ID:-none}'))")
RES=results/system/$RUN
mkdir -p "$OUT" "$RES"
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is) sha=$SHA"

python - "$SPLITS" "$OUT/train_cases.txt" "$OUT/threshold_cases.txt" <<'PY'
import sys, pandas as pd
s = pd.read_csv(sys.argv[1]); d = s[s.role == "dev"]
open(sys.argv[2], "w").write("\n".join(sorted(d[d.fold != 0].case_id)) + "\n")
open(sys.argv[3], "w").write("\n".join(sorted(d[d.fold == 0].case_id)) + "\n")
print(f"training cases {int((d.fold != 0).sum())}, threshold fold 0: {int((d.fold == 0).sum())}")
PY
cp "$OUT/train_cases.txt" "$OUT/threshold_cases.txt" "$RES/"

python -m partialref.system.reader_coverage --manifest results/manifest/20261107-1830-c2aa718-manifest \
  --readers results/propensity/20261111-2146-73f16cd-readers-dev --splits "$SPLITS" --out "$OUT/covered_types.json" \
  | tee "$RES/coverage.json"

# reference for the counts: the baseline recipe on the same cases, without B (so differences are B's alone)
( cd "$Q" && VQA_SFT_ROOT="$Q" python "$PROJECT_DIR/external/odin2026/vqa/code/build_sft_targets.py" \
    --qa-jsonl "$BASE/qa_pairs.jsonl" --gt-dir "$BASE/gt" --schema "$SCHEMA" \
    --include-arch --evidence-from "$EVID" \
    --supervise maxilla_sinus_left.scope maxilla_sinus_right.scope \
    --neg-cap 6.0 --seed 42 \
    --case-list "$OUT/train_cases.txt" \
    --out "$OUT/sft_targets_noB.jsonl" ) > "$RES/build_noB.log"

( cd "$Q" && VQA_SFT_ROOT="$Q" python "$PROJECT_DIR/external/odin2026/vqa/code/build_sft_targets.py" \
    --qa-jsonl "$BASE/qa_pairs.jsonl" --gt-dir "$BASE/gt" --schema "$SCHEMA" \
    --include-arch --evidence-from "$EVID" \
    --supervise maxilla_sinus_left.scope maxilla_sinus_right.scope \
    --neg-cap 6.0 --seed 42 \
    --case-list "$OUT/train_cases.txt" --covered-types "$OUT/covered_types.json" \
    --out "$OUT/sft_targets_B.jsonl" ) | tee "$RES/build.log"

python -m partialref.system.tooth_score_rows --rows "$OUT/sft_targets_B.jsonl" --scores "$SCORES" \
  --out "$OUT/sft_targets.jsonl" | tee "$RES/scored.json"

# counts: our rows vs the baseline recipe on the same cases (mask reasons per field; supervised fields)
python - "$OUT/sft_targets_noB.jsonl" "$OUT/sft_targets.jsonl" "$OUT/train_cases.txt" "$RES/counts.json" <<'PY'
import collections, json, sys
cases = set(open(sys.argv[3]).read().split())
def load(p):
    return [r for r in map(json.loads, open(p)) if r["case_id"] in cases]
def tally(rows):
    t = collections.defaultdict(collections.Counter)
    for r in rows:
        for fact, fields in r["mask"].items():
            short = fact.replace(f"tooth_{r['fdi']}_", "tooth_") if "fdi" in r else fact
            for f, why in fields.items():
                t[f"{short}.{f}"][why or "SUPERVISED"] += 1
    return t
base, ours = load(sys.argv[1]), load(sys.argv[2])
tb, to = tally(base), tally(ours)
fields = {k: {"baseline": dict(tb[k]), "ours": dict(to[k])} for k in sorted(set(tb) | set(to))
          if to[k].get("unread") or tb[k] != to[k]}
res = {"cases": len(cases), "rows": {"baseline": len(base), "ours": len(ours)},
       "tooth_rows": {"baseline": sum("fdi" in r for r in base), "ours": sum("fdi" in r for r in ours)},
       "scored_tooth_rows": sum(1 for r in ours if r["call"].get("tooth_scores")),
       "unread_total": sum(c.get("unread", 0) for c in to.values()),
       "supervised_total": {"baseline": sum(c["SUPERVISED"] for c in tb.values()),
                            "ours": sum(c["SUPERVISED"] for c in to.values())},
       "fields_that_differ": fields}
json.dump(res, open(sys.argv[4], "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "fields_that_differ"}, indent=1))
for k, v in fields.items():
    print(f"{k:55} base {v['baseline']}  ours {v['ours']}")
PY

# one decoded prompt with the score block, for Shivam to read (prompt text only: no answers, no report text)
python - "$OUT/sft_targets.jsonl" "$Q" "$OUT/example_prompt.txt" <<'PY'
import json, sys
sys.path.insert(0, "external/odin2026/vqa/code")
from pathlib import Path
import sft_prompt as SP
row = next(r for r in map(json.loads, open(sys.argv[1])) if r["call"].get("tooth_scores")
           and r["call"]["tooth_scores"]["EndodonticTreatment"] > 0.5)
msgs, _ = SP.build_row_messages(row, Path(sys.argv[2]))
text = "\n\n".join(f"=== {m['role']} ===\n" + (m["content"] if isinstance(m["content"], str) else
       "\n".join(b["text"] if b["type"] == "text" else "[image]" for b in m["content"])) for m in msgs)
open(sys.argv[3], "w").write(f"{row['case_id']} tooth {row['fdi']}\n\n" + text)
print(f"example prompt: {row['case_id']} tooth {row['fdi']} -> {sys.argv[3]}")
PY
python - "$RES" "$OUT" "$SCORES" "$EVID" <<'PY'
import hashlib, sys
from pathlib import Path
from partialref.provenance import write_provenance
res, out = Path(sys.argv[1]), Path(sys.argv[2])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]
write_provenance(res, extra={"rows_dir": str(out), "scores": sys.argv[3], "evidence": sys.argv[4],
                             "threshold_fold": 0, "covered_types_sha256": sha(out / "covered_types.json"),
                             "rows_sha256": {f: sha(out / f) for f in ("sft_targets_noB.jsonl", "sft_targets_B.jsonl",
                                                                         "sft_targets.jsonl")}})
PY
echo "results: $RES  rows: $OUT"
echo "done=$(date -Is)"
