#!/usr/bin/env bash
#SBATCH --job-name=pr-score-extras
#SBATCH --partition=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Step 5 secondary scores (reports/EVAL_PLAN.md §4 items 3, 4 and breakdowns): (1) per-tooth features on the test
# set's reference outlines (tooth_features --role test, no label fixes), (2) partialref.system.score_extras for the
# test set (corrected precision, crowns against the outlines, breakdowns) and centre A (breakdowns).
#   sbatch jobs/score_extras.sbatch
set -euo pipefail
source /msc/home/ssingh54/partial-refs/jobs/env.sh
cd "$PROJECT_DIR"
RUN=data/final/20261216-1334-80ffbcf-final-638872
RES=results/final/20261216-1334-80ffbcf-final-638872
SHA=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain -- src jobs configs tests)" ] || { echo "uncommitted or untracked code"; exit 1; }
echo "node=$(hostname) job=$SLURM_JOB_ID sha=$SHA start=$(date -Is)"
FEAT=results/perception/$(python -m partialref.perception.tooth_features --splits configs/splits/v1/splits.csv \
  --role test --tf3-dir /msc/home/ssingh54/sae_tooth/data/raw/toothfairy3 --workers 8 --tag tooth-features-test-outlines \
  | python -c 'import json,sys; print(json.loads(sys.stdin.read())["run_id"])')
echo "test outline features: $FEAT"
python - "$FEAT" <<'PY'
import json, sys, pandas as pd
d = pd.read_parquet(f"{sys.argv[1]}/tooth_features.parquet")
s = json.load(open(f"{sys.argv[1]}/summary.json"))
print(f"cases {d.case_id.nunique()}, teeth {len(d)}, case errors {len(s.get('case_errors', []))}")
PY
python -m partialref.system.score_extras --run "$RUN" --role test --test-features "$FEAT" --out "$RES/extras-test-$SHA"
python -m partialref.system.score_extras --run "$RUN" --role external_A --out "$RES/extras-external_A-$SHA"
echo "done=$(date -Is)"
