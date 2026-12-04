#!/bin/bash -l
#SBATCH --job-name=step4a_generic_remote_test
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/step4a_generic_remote_test_%j.out
#SBATCH --error=logs/step4a_generic_remote_test_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# module/dcsrsoft scripts reference unset vars internally, so -u must stay
# off until after they load (same fix/comment as sbatch_step3_remote_test.sh).
set -eo pipefail

# =============================================================================
# step4a (pipeline "mots-clés génériques") via the UNIL litellm proxy
# (CSCS-hosted swiss-ai/Apertus-v1.5-70B), CPU only.
#
# 2026-12-04 -- byte-identical clone of sbatch_step4a_remote_test.sh. Who is
# voicing the criticism, and how, does not depend on whether the criticised
# target is a named department or a generic concept like "la bureaucratie" --
# see the discussion in src/keywords_list_generic.py's module docstring for
# why step4a/step4b stay meaningful here while step5/step6 do not (this
# pipeline stops after step4b, deliberately).
#
# Output goes to its OWN directory (data/output/step4a_generic_remote/),
# never data/output/step4a_remote/.
#
# Usage:
#   sbatch sbatch_step4a_generic_remote_test.sh [<input>] [<model>]
# =============================================================================

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO

# I/O
INPUT=${1:-"${WORKDIR}/data/output/step3_generic_remote_merged/results.parquet"}
OUTPUT_BASE=${WORKDIR}/data/output/step4a_generic_remote
TEXT_COL=text
N_ROWS=0

# Model / backend
MODEL_PATH=${2:-"swiss-ai/Apertus-v1.5-70B"}
BACKEND=litellm
API_BASE=${API_BASE:-"https://litellm.dcsr.unil.ch/v1"}
API_KEY_ENV=UNIL_LITELLM_API_KEY
CONCURRENCY=${CONCURRENCY:-16}

# Inference: pass 1 (draft)
BATCH_SIZE=4
MAX_NEW_TOKENS=140
MAX_INPUT_TOKENS=16384
TEMPERATURE=0.0

# Pass 1 retries + last-resort force
DRAFT_MAX_RETRIES=2
RETRY_TEMPERATURE=0.4

# Pass "1.5" (pass1 coherence check, logit-probing) -- litellm only, same
# default as sbatch_step4a_remote_test.sh: disabled (Maxime's decision,
# 2026-11-24 -- mixed-to-negative signal on the main pipeline's own data).
PASS1_COHERENCE_CANDIDATE_LETTERS=A,B
PASS1_COHERENCE_BATCH_SIZE=32
PASS1_COHERENCE_CHECKPOINT_EVERY=200
PASS1_COHERENCE_THRESHOLD=${PASS1_COHERENCE_THRESHOLD:-0.5}
PASS1_COHERENCE_MARGIN=${PASS1_COHERENCE_MARGIN:-0.15}
SKIP_PASS1_COHERENCE=${SKIP_PASS1_COHERENCE:-1}

# Pass 2 ("forced re-search")
VERIFY_BATCH_SIZE=8
VERIFY_MAX_NEW_TOKENS=250
VERIFY_MAX_INPUT_TOKENS=16384
VERIFY_TEMPERATURE=0.0
SKIP_PASS2=${SKIP_PASS2:-0}

# Pass 3 ("pass2 coherence check", logit-probing)
COHERENCE_CANDIDATE_LETTERS=A,B
COHERENCE_BATCH_SIZE=32
COHERENCE_CHECKPOINT_EVERY=200
COHERENCE_THRESHOLD=${COHERENCE_THRESHOLD:-0.5}
COHERENCE_MARGIN=${COHERENCE_MARGIN:-0.15}
SKIP_COHERENCE=${SKIP_COHERENCE:-0}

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
echo "DRAFT_MAX_RETRIES=${DRAFT_MAX_RETRIES} | RETRY_TEMPERATURE=${RETRY_TEMPERATURE}"
echo "PASS1_COHERENCE_CANDIDATE_LETTERS=${PASS1_COHERENCE_CANDIDATE_LETTERS} | PASS1_COHERENCE_BATCH_SIZE=${PASS1_COHERENCE_BATCH_SIZE} | PASS1_COHERENCE_CHECKPOINT_EVERY=${PASS1_COHERENCE_CHECKPOINT_EVERY} | PASS1_COHERENCE_THRESHOLD=${PASS1_COHERENCE_THRESHOLD} | PASS1_COHERENCE_MARGIN=${PASS1_COHERENCE_MARGIN} | SKIP_PASS1_COHERENCE=${SKIP_PASS1_COHERENCE}"
echo "VERIFY_BATCH=${VERIFY_BATCH_SIZE} | VERIFY_MAX_NEW_TOKENS=${VERIFY_MAX_NEW_TOKENS} | VERIFY_MAX_INPUT_TOKENS=${VERIFY_MAX_INPUT_TOKENS} | VERIFY_TEMP=${VERIFY_TEMPERATURE} | SKIP_PASS2=${SKIP_PASS2}"
echo "COHERENCE_CANDIDATE_LETTERS=${COHERENCE_CANDIDATE_LETTERS} | COHERENCE_BATCH_SIZE=${COHERENCE_BATCH_SIZE} | COHERENCE_CHECKPOINT_EVERY=${COHERENCE_CHECKPOINT_EVERY} | COHERENCE_THRESHOLD=${COHERENCE_THRESHOLD} | COHERENCE_MARGIN=${COHERENCE_MARGIN} | SKIP_COHERENCE=${SKIP_COHERENCE}"

SKIP_PASS1_COHERENCE_FLAG=()
if [[ "${SKIP_PASS1_COHERENCE}" == "1" ]]; then
    SKIP_PASS1_COHERENCE_FLAG=(--skip_pass1_coherence)
fi

SKIP_PASS2_FLAG=()
if [[ "${SKIP_PASS2}" == "1" ]]; then
    SKIP_PASS2_FLAG=(--skip_pass2)
fi

SKIP_COHERENCE_FLAG=()
if [[ "${SKIP_COHERENCE}" == "1" ]]; then
    SKIP_COHERENCE_FLAG=(--skip_coherence)
fi

python scripts/step4a_source_attribution.py \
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
  --draft_max_retries       "$DRAFT_MAX_RETRIES" \
  --retry_temperature       "$RETRY_TEMPERATURE" \
  --verify_batch_size       "$VERIFY_BATCH_SIZE" \
  --verify_max_new_tokens   "$VERIFY_MAX_NEW_TOKENS" \
  --verify_max_input_tokens "$VERIFY_MAX_INPUT_TOKENS" \
  --verify_temperature      "$VERIFY_TEMPERATURE" \
  --pass1_coherence_candidate_letters   "$PASS1_COHERENCE_CANDIDATE_LETTERS" \
  --pass1_coherence_batch_size          "$PASS1_COHERENCE_BATCH_SIZE" \
  --pass1_coherence_checkpoint_every    "$PASS1_COHERENCE_CHECKPOINT_EVERY" \
  --pass1_coherence_threshold           "$PASS1_COHERENCE_THRESHOLD" \
  --pass1_coherence_margin              "$PASS1_COHERENCE_MARGIN" \
  --coherence_candidate_letters   "$COHERENCE_CANDIDATE_LETTERS" \
  --coherence_batch_size          "$COHERENCE_BATCH_SIZE" \
  --coherence_checkpoint_every    "$COHERENCE_CHECKPOINT_EVERY" \
  --coherence_threshold           "$COHERENCE_THRESHOLD" \
  --coherence_margin              "$COHERENCE_MARGIN" \
  --task_id 0 \
  --num_tasks 1 \
  "${SKIP_PASS1_COHERENCE_FLAG[@]}" \
  "${SKIP_PASS2_FLAG[@]}" \
  "${SKIP_COHERENCE_FLAG[@]}"

echo "Job finished."

# -- Auto-chain -----------------------------------------------------------------
OUTPUT_PARQUET="${OUTPUT_BASE}_task0_job${SLURM_JOB_ID}.parquet"
if [[ -f "$OUTPUT_PARQUET" ]]; then
    sbatch "${WORKDIR}/sbatch_step4b_logit_generic_remote_test.sh" "${OUTPUT_PARQUET}" "${MODEL_PATH}"
    echo "[chain] -> sbatch_step4b_logit_generic_remote_test.sh submitted (input: ${OUTPUT_PARQUET})"
else
    echo "[chain] WARNING: expected output ${OUTPUT_PARQUET} not found -- NOT chaining to"
    echo "[chain] sbatch_step4b_logit_generic_remote_test.sh. Check the log above for errors and, if"
    echo "[chain] the run actually succeeded under a different path, chain manually:"
    echo "[chain]   sbatch sbatch_step4b_logit_generic_remote_test.sh <path> ${MODEL_PATH}"
fi
