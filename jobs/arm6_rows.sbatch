#!/usr/bin/env bash
#SBATCH --job-name=pr-arm6-rows
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Rebuild check of the released V2V2R arm-6 training rows from V2V2R's project backup
# (DECISIONS 2026-12-04; partialref.baseline.arm6_rows). Nothing from the backup enters the repo:
# inputs, data root and rebuilt rows stay under $BACKUP; only counts go to results/.
#   sbatch jobs/arm6_rows.sbatch
set -euo pipefail
source /msc/home/ssingh54/partial-refs/jobs/env.sh
cd "$PROJECT_DIR"
BACKUP=${BACKUP:-$HOME/TF4_Chen_Backup}
P=$BACKUP/extract/project_ToothFairy4
ROOT=$BACKUP/rebuild_root
OUTROWS=$BACKUP/rebuild/sft_targets_arm6_${GT_SUBDIR:-ground_truth}.jsonl
REF=$P/outputs/training_results/vsft_pool_training/sft_targets.jsonl
# ground-truth folder under dataset/training/outputs/: ground_truth (files dated 2026-09-30, after both builds)
# or ground_truth_human (dated 2026-08-19, between the last GT job 2026-08-12 and the reference build 2026-08-22)
GT_SUBDIR=${GT_SUBDIR:-ground_truth}
GT=$P/dataset/training/outputs/$GT_SUBDIR
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is) sha=$(git rev-parse --short HEAD)"

# 1. inputs not extracted yet: payload, schema, ground truth, validate list (symlinks, names only)
if [ ! -s "$P/outputs/training_results/payload_training_582/qa_pairs.jsonl" ] || [ ! -d "$GT" ] \
   || [ ! -d "$P/dataset/validate/images" ]; then
  zstd -dc "$BACKUP/project_ToothFairy4_final.tar.zst" | tar -xf - -C "$BACKUP/extract" --wildcards \
    "project_ToothFairy4/outputs/training_results/payload_training_582/*" \
    "project_ToothFairy4/dataset/training/outputs/$GT_SUBDIR/*" \
    "project_ToothFairy4/dataset/validate/images/*"
fi
echo "ground truth ($GT_SUBDIR) files: $(ls "$GT" | wc -l)  validate: $(ls "$P/dataset/validate/images" | wc -l)"

# 2. schema as committed at V2V2R e6d1216 (the working-tree copy in the backup was edited on 2026-08-31);
#    must equal the payload's SCHEMA.sha256 pin (the build checks it and stops otherwise)
SCHEMA=$BACKUP/rebuild/schema_e6d1216.json
mkdir -p "$BACKUP/rebuild"
git -c safe.directory='*' --git-dir="$P/.git" show e6d1216:schema/schema.json > "$SCHEMA"
echo "schema sha256 $(sha256sum "$SCHEMA" | cut -c1-12)  pin $(cut -c1-12 "$P/outputs/training_results/payload_training_582/SCHEMA.sha256")"

# 2b. data root: schema + validate list (symlinks), empty placeholders for the images the reference rows use
python -m partialref.baseline.arm6_rows stage --ref "$REF" --backup "$P" --root "$ROOT" --schema "$SCHEMA"

# 3. the submitted build_sft_targets.py, arm-6 flags (V2V2R f0bfd0c); cwd = data root for the parity probe
mkdir -p "$(dirname "$OUTROWS")"
( cd "$ROOT" && VQA_SFT_ROOT="$ROOT" python "$PROJECT_DIR/external/odin2026/vqa/code/build_sft_targets.py" \
    --qa-jsonl "$P/outputs/training_results/payload_training_582/qa_pairs.jsonl" \
    --gt-dir "$GT" \
    --include-arch \
    --evidence-from "$P/outputs/training_results/vsft_pool_training/evidence_27b_screened" \
    --supervise maxilla_sinus_left.scope maxilla_sinus_right.scope \
    --neg-cap 6.0 --seed 42 \
    --out "$OUTROWS" )

# 4. compare with the reference (all fields except visual_evidence) and count visual_evidence
RUN=$(python -c "from partialref.provenance import make_run_id; print(make_run_id('arm6-rows-${GT_SUBDIR}-${SLURM_JOB_ID:-none}'))")
python -m partialref.baseline.arm6_rows check --ref "$REF" --rebuilt "$OUTROWS" --out "results/baseline/$RUN"
echo "results: results/baseline/$RUN"
echo "done=$(date -Is)"
