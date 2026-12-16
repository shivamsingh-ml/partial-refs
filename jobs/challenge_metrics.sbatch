#!/usr/bin/env bash
#SBATCH --job-name=pr-challenge
#SBATCH --partition=gpu
#SBATCH --qos=a100
#SBATCH --account=uzk
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Step 5, challenge metrics for comparability only (reports/EVAL_PLAN.md §4 item 7, amendment 9: V1-V5):
# BLEU-4, METEOR, RadFact logical P/R/F1 and the final score with V2V2R's copy of the official scorer
# (external/odin2026/vqa/code/official_ranking.py, defaults: normal-findings filter on, first reference only as in
# V2V2R's runs). Judge Qwen3-14B bf16, max length 8192, served as qwen3-14b-text -- V2V2R's scripts/evaluation.sh
# settings, except gpu-memory 0.92 (more KV cache for parallel requests; does not change scores). Scorer env pr_eval:
# radfact_lite git 053f680 (prompts "2026-08-09+", as V2V2R's summary.json records), nltk + WordNet.
# Test and centre A scored separately (corpus-level BLEU per role). The five versions of a role run in parallel
# against one server (per-case scores are independent; batching can only change bf16 rounding). Batch size 1, so a
# failed judge call loses one case; cases without a RadFact score are retried once and then counted.
# Added after the primary results (DECISIONS 2026-12-16): RadFact etc. also against the SECOND report of each
# double-read case (references_r2), all versions, under $OUT/ref2/; the job prints mean per-case RadFact F1 against
# reader 1 vs reader 2 on the same cases.
# Report text never appears in the job log; scorer.log (results/, gitignored) can hold model JSON on a failed call.
#   check:  LIMIT=3 VERSIONS=V1,V3 sbatch --export=ALL --time=01:00:00 jobs/challenge_metrics.sbatch
#   full:   sbatch jobs/challenge_metrics.sbatch
set -euo pipefail
source /msc/home/ssingh54/partial-refs/jobs/env.sh
cd "$PROJECT_DIR"
for v in $(compgen -e | grep -E '^(VQA_|TEMPERATURE|RADFACT_|OPENAI_LOG)'); do unset "$v"; done
RUN=data/final/20261216-1334-80ffbcf-final-638872
VERSIONS=${VERSIONS:-V1,V2,V3,V4,V5}; LIMIT=${LIMIT:-0}
SHA=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain -- src jobs configs tests external)" ] || { echo "uncommitted or untracked code"; exit 1; }
TAG=challenge-$SHA; [ "$LIMIT" = 0 ] || TAG+="-check$LIMIT"
OUT=results/final/20261216-1334-80ffbcf-final-638872/$TAG
[ ! -e "$OUT" ] || { echo "output folder exists: $OUT"; exit 1; }
mkdir -p "$OUT"
echo "node=$(hostname) job=$SLURM_JOB_ID sha=$SHA versions=$VERSIONS limit=$LIMIT out=$OUT start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# inputs, before the GPU server starts
REFS=$RUN/references
if [ ! -f "${REFS}_manifest.json" ]; then
  rm -rf "$REFS"
  python -m partialref.system.challenge_inputs --tf4-dir /msc/home/ssingh54/Datasets/ToothFairy4 --cases "$RUN/cases.txt" --out "$REFS"
fi
REFS2=$RUN/references_r2
if [ ! -f "${REFS2}_manifest.json" ]; then
  rm -rf "$REFS2"
  python -m partialref.system.challenge_inputs --tf4-dir /msc/home/ssingh54/Datasets/ToothFairy4 --cases "$RUN/cases.txt" --rank 2 --out "$REFS2"
fi
for ROLE in test external_A; do
  python - "$RUN/cases.txt" "$ROLE" "$LIMIT" > "$OUT/cases_$ROLE.txt" <<'PY'
import sys, pandas as pd
cases = open(sys.argv[1]).read().split()
sp = pd.read_csv("configs/splits/v1/splits.csv"); keep = set(sp.loc[sp.role == sys.argv[2], "case_id"])
sel = [c for c in cases if c in keep]; n = int(sys.argv[3])
print("\n".join(sel[:n] if n else sel))
PY
  # double-read cases of the role (a second reference exists); with LIMIT, the first LIMIT of them
  python - "$OUT/cases_$ROLE.txt" "$REFS2" "$LIMIT" "$RUN/cases.txt" "$ROLE" > "$OUT/cases2_$ROLE.txt" <<'PY'
import sys, os, pandas as pd
cases = open(sys.argv[4]).read().split()
sp = pd.read_csv("configs/splits/v1/splits.csv"); keep = set(sp.loc[sp.role == sys.argv[5], "case_id"])
sel = [c for c in cases if c in keep and os.path.exists(f"{sys.argv[2]}/{c}_1.txt")]; n = int(sys.argv[3])
print("\n".join(sel[:n] if n else sel))
PY
done
echo "double-read cases (second reference): test $(grep -c . "$OUT/cases2_test.txt" || true), external_A $(grep -c . "$OUT/cases2_external_A.txt" || true)"
NT=$(wc -l < "$OUT/cases_test.txt"); NA=$(wc -l < "$OUT/cases_external_A.txt")
WANT_T=$([ "$LIMIT" = 0 ] && echo 107 || echo "$LIMIT"); WANT_A=$([ "$LIMIT" = 0 ] && echo 95 || echo "$LIMIT")
[[ "$NT" == "$WANT_T" && "$NA" == "$WANT_A" ]] || { echo "case lists: test $NT, external_A $NA (want $WANT_T, $WANT_A)"; exit 1; }
EVAL_PY=$HOME/miniconda3/envs/pr_eval/bin/python
VLLM=$HOME/miniconda3/envs/pr_serve/bin/vllm
{
  "$EVAL_PY" - <<'PY'
import importlib.metadata as m, importlib.util, sys
sys.path.insert(0, "external/odin2026/vqa/code")
import official_ranking as o
assert importlib.util.find_spec("radfact_lite.finding_filter") is not None, "radfact_lite prompts are not 2026-08-09+"
assert o.has_wordnet(), "WordNet missing: METEOR would fall back to another scorer"
print("radfact_lite", m.version("radfact-lite"), "prompts", o._radfact_prompt_revision(), "wordnet yes")
print("nltk", m.version("nltk"), "openai", m.version("openai"), "python", sys.version.split()[0])
PY
  echo "radfact_lite commit $(git -C "$HOME/src/radfact_lite" rev-parse HEAD)"
  echo "vllm $("$VLLM" --version 2>/dev/null | tail -1)"
} | tee "$OUT/scorer_env.txt"

MODEL=$PROJECT_DIR/models/Qwen3-14B
PORT=$((21000 + SLURM_JOB_ID % 9000))
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HOME=$PROJECT_DIR/.cache/hf VLLM_CACHE_ROOT=$PROJECT_DIR/.cache/vllm PYTHONHASHSEED=0 VLLM_DUMMY_KEY=EMPTY
HELP=$("$VLLM" serve --help=all 2>/dev/null || true)
NOLOG=""; grep -q -- "--disable-log-requests" <<<"$HELP" && NOLOG="--disable-log-requests"
"$VLLM" serve "$MODEL" --served-model-name qwen3-14b-text --port "$PORT" --host 127.0.0.1 \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.92 $NOLOG > "$OUT/vllm_server.log" 2>&1 &
SERVER=$!
cleanup() {
  kill $SERVER 2>/dev/null || true
  local n; n=$(grep -cE "Received request|prompt:|Prompt:" "$OUT/vllm_server.log" 2>/dev/null || true)
  echo "server-log lines that look like logged requests: ${n:-0}"
  echo "non-200 responses in the server log: $(grep -E '"POST /v1/chat/completions' "$OUT/vllm_server.log" 2>/dev/null | grep -vc ' 200' || true)"
  if [[ "${n:-0}" != "0" ]]; then echo "WARNING: request logging appears ON; deleting the server log"; rm -f "$OUT/vllm_server.log"; fi
}
trap cleanup EXIT
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q qwen3-14b-text && { echo "server ready after $((i*10)) s"; break; }
  kill -0 $SERVER 2>/dev/null || { echo "server died"; grep -E "ERROR|Error|Traceback" "$OUT/vllm_server.log" | tail -5; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q qwen3-14b-text || { echo "server not ready after 20 min"; exit 1; }

score() {   # role version pass [base refs cases-prefix] -> runs the scorer (resumes), appends to scorer.log
  local B=${4:-$OUT} R=${5:-$REFS} L=${6:-cases}
  local D=$B/$1/$2; mkdir -p "$D"
  mapfile -t CASES < "$OUT/${L}_$1.txt"
  [ "${#CASES[@]}" -gt 0 ] || return 0
  "$EVAL_PY" external/odin2026/vqa/code/official_ranking.py --schema external/odin2026/vqa/schema/schema.json \
    --synthesized-dir "$RUN/$2/reports" --reports-dir "$R" --out-dir "$D" \
    --judge-backend vllm --vllm-url "http://127.0.0.1:$PORT/v1" --model qwen3-14b-text \
    --batch-size 1 --resume --case-ids "${CASES[@]}" >> "$D/scorer.log" 2>&1 || echo "$1 $2 pass $3: scorer exit $?"
}
drop_unscored() {   # role version [base]: removes rows without a RadFact score so --resume redoes them; prints how many
  "$EVAL_PY" - "${3:-$OUT}/$1/$2/results.jsonl" <<'PY'
import json, sys
p = sys.argv[1]
try:
    rows = [json.loads(l) for l in open(p) if l.strip()]
except FileNotFoundError:
    rows = []
keep = [r for r in rows if r.get("radfact_logical_f1", r.get("logical_f1")) is not None]
open(p, "w").write("".join(json.dumps(r) + "\n" for r in keep))
print(len(rows) - len(keep))
PY
}
for ROLE in test external_A; do
  T0=$(date +%s)
  PIDS=(); for V in ${VERSIONS//,/ }; do score "$ROLE" "$V" 1 & PIDS+=($!); done; wait "${PIDS[@]}"   # not the server
  for V in ${VERSIONS//,/ }; do
    n=$(drop_unscored "$ROLE" "$V"); [ "$n" = 0 ] || { echo "$ROLE $V: $n cases without RadFact, retrying once"; score "$ROLE" "$V" 2; }
  done
  echo "$ROLE: $(( $(date +%s) - T0 )) s for $(wc -l < "$OUT/cases_$ROLE.txt") cases x ${VERSIONS//,/ }"
  for V in ${VERSIONS//,/ }; do
    D=$OUT/$ROLE/$V
    "$EVAL_PY" - "$D" "$OUT/cases_$ROLE.txt" <<'PY' || echo "$ROLE $V: no summary"
import json, sys
d, want = sys.argv[1], len(open(sys.argv[2]).read().split())
rows = [json.loads(l) for l in open(f"{d}/results.jsonl") if l.strip()]
rf = sum(r.get("radfact_logical_f1", r.get("logical_f1")) is not None for r in rows)
a = json.load(open(f"{d}/summary.json"))["aggregate"]
keys = ("bleu_4", "meteor", "captioning_score", "logical_precision", "logical_recall", "clinical_score", "final_score")
print(f"{d.split('/')[-2]} {d.split('/')[-1]}: cases {want}, rows {len(rows)}, with RadFact {rf}  " +
      "  ".join(f"{k}={a[k]:.4f}" for k in keys if isinstance(a.get(k), (int, float))))
PY
    echo "   warn/error lines in scorer.log: $(grep -c '\[WARN\]\|\[ERROR\]\|Traceback' "$D/scorer.log" || true)"
  done
done
# second reader as reference (double-read cases only)
for ROLE in test external_A; do
  [ -s "$OUT/cases2_$ROLE.txt" ] || continue
  T0=$(date +%s)
  PIDS=(); for V in ${VERSIONS//,/ }; do score "$ROLE" "$V" 1 "$OUT/ref2" "$REFS2" cases2 & PIDS+=($!); done; wait "${PIDS[@]}"
  for V in ${VERSIONS//,/ }; do
    n=$(drop_unscored "$ROLE" "$V" "$OUT/ref2")
    [ "$n" = 0 ] || { echo "ref2 $ROLE $V: $n cases without RadFact, retrying once"; score "$ROLE" "$V" 2 "$OUT/ref2" "$REFS2" cases2; }
  done
  echo "ref2 $ROLE: $(( $(date +%s) - T0 )) s for $(wc -l < "$OUT/cases2_$ROLE.txt") cases x ${VERSIONS//,/ }"
  for V in ${VERSIONS//,/ }; do
    "$EVAL_PY" - "$OUT/$ROLE/$V/results.jsonl" "$OUT/ref2/$ROLE/$V/results.jsonl" <<'PY' || echo "ref2 $ROLE $V: no comparison"
import json, sys, statistics as st
f = lambda p: {r["case_id"]: r.get("logical_f1") for r in (json.loads(l) for l in open(p) if l.strip())}
a, b = f(sys.argv[1]), f(sys.argv[2])
both = [c for c in b if b[c] is not None and a.get(c) is not None]
if both:
    d = [b[c] - a[c] for c in both]
    print(f"ref2 {sys.argv[2].split('/')[-3]} {sys.argv[2].split('/')[-2]}: {len(both)} cases, mean RadFact F1 reader 1 "
          f"{st.mean(a[c] for c in both):.4f}, reader 2 {st.mean(b[c] for c in both):.4f}, "
          f"mean |difference| per case {st.mean(abs(x) for x in d):.4f}")
PY
  done
done
echo "done=$(date -Is)"
