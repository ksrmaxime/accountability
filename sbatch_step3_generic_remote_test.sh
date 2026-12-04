#!/bin/bash -l
#SBATCH --job-name=step3_generic_remote_test
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/step3_generic_remote_test_%j.out
#SBATCH --error=logs/step3_generic_remote_test_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# module/dcsrsoft scripts reference unset vars internally, so -u must stay
# off until after they load (same fix/comment as sbatch_step3_remote_test.sh).
set -eo pipefail

# =============================================================================
# step3 (pipeline "mots-clés génériques") via the UNIL litellm proxy
# (CSCS-hosted swiss-ai/Apertus-v1.5-70B), CPU only.
#
# 2026-12-04 -- byte-identical clone of sbatch_step3_remote_test.sh (same
# script, scripts/step3_criticism_detection.py, same prompts, same backend
# config) -- the criticism-detection question ("is there criticism aimed at
# {keyword}") is exactly as meaningful for a generic concept ("la
# bureaucratie") as for a named department, so nothing about step3 itself
# needed to change. Only INPUT/OUTPUT_BASE differ, and the auto-chain at
# the bottom points to the generic step4a script, never the main pipeline's.
#
# Output goes to its OWN directory (data/output/step3_generic_remote/),
# never data/output/step3_remote/, so this never collides with or gets
# confused for the main pipeline's run.
#
# Usage:
#   sbatch sbatch_step3_generic_remote_test.sh [<input>] [<model>]
#
#   <input>  : step 2 (generic) output (parquet/csv) -- defaults to the
#              pointer sbatch_step2_generic.sh writes
#              (data/processed/.last_step2_generic).
#   <model>  : remote model identifier -- defaults to MODEL below.
# =============================================================================

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO

# I/O
INPUT=${1:-"$(cat "${WORKDIR}/data/processed/.last_step2_generic" 2>/dev/null || echo "${WORKDIR}/data/processed/step2_clean_generic.parquet")"}
OUTPUT_BASE=${WORKDIR}/data/output/step3_generic_remote
TEXT_COL=text
N_ROWS=0        # 0 = toutes les lignes ; mettre ex. 20 pour un essai rapide avant le run complet

# Model / backend
MODEL_PATH=${2:-"swiss-ai/Apertus-v1.5-70B"}
BACKEND=litellm
API_BASE=${API_BASE:-"https://litellm.dcsr.unil.ch/v1"}
API_KEY_ENV=UNIL_LITELLM_API_KEY
CONCURRENCY=${CONCURRENCY:-16}

# Inference -- same defaults as sbatch_step3_remote_test.sh.
BATCH_SIZE=4
MAX_NEW_TOKENS=140
MAX_INPUT_TOKENS=24576
TEMPERATURE=0.0

# Pass 2 (verify)
VERIFY_BATCH_SIZE=16
VERIFY_MAX_NEW_TOKENS=8
VERIFY_MAX_INPUT_TOKENS=512
VERIFY_TEMPERATURE=0.0

# Pass 1 retries + last-resort force
DRAFT_MAX_RETRIES=2
RETRY_TEMPERATURE=0.4

# Validation pass (logit-probing)
CANDIDATE_LETTERS=A,B
VALIDATION_BATCH_SIZE=32
VALIDATION_CHECKPOINT_EVERY=200
VALIDATION_INPUT=${VALIDATION_INPUT:-justification}
VALIDATION_THRESHOLD=${VALIDATION_THRESHOLD:-0.30}
SKIP_VALIDATION=${SKIP_VALIDATION:-0}
VALIDATION_SCOPE=${VALIDATION_SCOPE:-yes_only}
VALIDATION_THRESHOLD_NO_TO_YES=${VALIDATION_THRESHOLD_NO_TO_YES:-}

# =============================================================================

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$WORKDIR"

module purge
dcsrsoft use 20241118
module load python/3.12.1

set -u
source .venv/bin/activate

mkdir -p logs data/output

echo "=== RUN CONFIG (generic keywords, remote/litellm, CPU-only) ==="
echo "HOST=$(hostname) PARTITION=${SLURM_JOB_PARTITION:-<unset>} JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "DATE=$(date -Is)"
echo "INPUT=${INPUT} | OUTPUT_BASE=${OUTPUT_BASE} | TEXT_COL=${TEXT_COL} | N_ROWS=${N_ROWS}"
echo "BACKEND=${BACKEND} | MODEL_PATH=${MODEL_PATH} | API_BASE=${API_BASE} | CONCURRENCY=${CONCURRENCY}"
echo "BATCH=${BATCH_SIZE} | MAX_NEW_TOKENS=${MAX_NEW_TOKENS} | MAX_INPUT_TOKENS=${MAX_INPUT_TOKENS} | TEMP=${TEMPERATURE}"
echo "VERIFY_BATCH=${VERIFY_BATCH_SIZE} | VERIFY_MAX_NEW_TOKENS=${VERIFY_MAX_NEW_TOKENS} | VERIFY_MAX_INPUT_TOKENS=${VERIFY_MAX_INPUT_TOKENS} | VERIFY_TEMP=${VERIFY_TEMPERATURE}"
echo "DRAFT_MAX_RETRIES=${DRAFT_MAX_RETRIES} | RETRY_TEMPERATURE=${RETRY_TEMPERATURE}"
echo "CANDIDATE_LETTERS=${CANDIDATE_LETTERS} | VALIDATION_BATCH_SIZE=${VALIDATION_BATCH_SIZE} | VALIDATION_CHECKPOINT_EVERY=${VALIDATION_CHECKPOINT_EVERY} | SKIP_VALIDATION=${SKIP_VALIDATION} | VALIDATION_INPUT=${VALIDATION_INPUT} | VALIDATION_THRESHOLD=${VALIDATION_THRESHOLD} | VALIDATION_SCOPE=${VALIDATION_SCOPE} | VALIDATION_THRESHOLD_NO_TO_YES=${VALIDATION_THRESHOLD_NO_TO_YES:-<unset>}"

SKIP_VALIDATION_FLAG=()
if [[ "${SKIP_VALIDATION}" == "1" ]]; then
    SKIP_VALIDATION_FLAG=(--skip_validation)
fi

VALIDATION_THRESHOLD_NO_TO_YES_FLAG=()
if [[ -n "${VALIDATION_THRESHOLD_NO_TO_YES}" ]]; then
    VALIDATION_THRESHOLD_NO_TO_YES_FLAG=(--validation_threshold_no_to_yes "${VALIDATION_THRESHOLD_NO_TO_YES}")
fi

python scripts/step3_criticism_detection.py \
  --input             "$INPUT" \
  --output_base       "$OUTPUT_BASE" \
  --text_col          "$TEXT_COL" \
  --n_rows            "$N_ROWS" \
  --model_path        "$MODEL_PATH" \
  --backend           "$BACKEND" \
  --api_base          "$API_BASE" \
  --api_key_env       "$API_KEY_ENV" \
  --concurrency       "$CONCURRENCY" \
  --batch_size        "$BATCH_SIZE" \
  --max_new_tokens    "$MAX_NEW_TOKENS" \
  --max_input_tokens  "$MAX_INPUT_TOKENS" \
  --temperature       "$TEMPERATURE" \
  --verify_batch_size       "$VERIFY_BATCH_SIZE" \
  --verify_max_new_tokens   "$VERIFY_MAX_NEW_TOKENS" \
  --verify_max_input_tokens "$VERIFY_MAX_INPUT_TOKENS" \
  --verify_temperature      "$VERIFY_TEMPERATURE" \
  --draft_max_retries       "$DRAFT_MAX_RETRIES" \
  --retry_temperature       "$RETRY_TEMPERATURE" \
  --candidate_letters       "$CANDIDATE_LETTERS" \
  --validation_batch_size   "$VALIDATION_BATCH_SIZE" \
  --validation_checkpoint_every "$VALIDATION_CHECKPOINT_EVERY" \
  --validation_input        "$VALIDATION_INPUT" \
  --validation_threshold    "$VALIDATION_THRESHOLD" \
  --validation_scope        "$VALIDATION_SCOPE" \
  --task_id 0 \
  --num_tasks 1 \
  "${SKIP_VALIDATION_FLAG[@]}" \
  "${VALIDATION_THRESHOLD_NO_TO_YES_FLAG[@]}"

echo "Job finished."

# -- Auto-chain -----------------------------------------------------------------
# Single-job equivalent of the main pipeline's merge-script chain: this
# script's own output IS the one file step4a needs (--task_id 0 --num_tasks
# 1), handed straight to sbatch_step4a_generic_remote_test.sh, carrying
# MODEL_PATH forward.
OUTPUT_PARQUET="${OUTPUT_BASE}_task0_job${SLURM_JOB_ID}.parquet"
if [[ -f "$OUTPUT_PARQUET" ]]; then
    sbatch "${WORKDIR}/sbatch_step4a_generic_remote_test.sh" "${OUTPUT_PARQUET}" "${MODEL_PATH}"
    echo "[chain] -> sbatch_step4a_generic_remote_test.sh submitted (input: ${OUTPUT_PARQUET})"
else
    echo "[chain] WARNING: expected output ${OUTPUT_PARQUET} not found -- NOT chaining to"
    echo "[chain] sbatch_step4a_generic_remote_test.sh. Check the log above for errors and, if the run"
    echo "[chain] actually succeeded under a different path, chain manually:"
    echo "[chain]   sbatch sbatch_step4a_generic_remote_test.sh <path> ${MODEL_PATH}"
fi
