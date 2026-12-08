#!/bin/bash -l
#SBATCH --job-name=step7_remote_test
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/step7_remote_test_%j.out
#SBATCH --error=logs/step7_remote_test_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# module/dcsrsoft scripts reference unset vars internally, so -u must stay
# off until after they load (same fix/comment as sbatch_step3/6_remote_test.sh).
set -eo pipefail

# =============================================================================
# step7 (response strategy typology) via the UNIL litellm proxy, CPU only.
#
# 2026-12-08 -- NEW STEP, created at Maxime's request, running ONLY on rows
# step 6 confirmed as having a response (admin_response == "YES"). Classifies
# HOW the criticised entity responds, into Maxime's 7-category typology
# (DENIAL, JUSTIFICATION, RESPONSIBILITY_DEFLECTION, MINIMIZATION,
# ACKNOWLEDGMENT, CORRECTIVE_ACTION, PROCEDURAL_RESPONSE) -- MULTI-label,
# several can apply to the same response at once. See
# src/step7_prompts_remote.py's module docstring for the full logit-vs-
# free-text design discussion, and scripts/step7_response_strategy.py's own
# docstring for the parser. No local/GPU version exists yet -- litellm only.
#
# This is now the LAST stage of the chained remote pipeline -- step 6's
# own sbatch script (sbatch_step6_remote_test.sh) auto-chains into this one.
#
# API key / DISABLE_THINKING / CONCURRENCY=4 default: same conventions as
# every other *_remote_test.sh script -- see sbatch_step3_remote_test.sh's
# header comment for the full rationale.
#
# Usage:
#   sbatch sbatch_step7_remote_test.sh [<input>] [<model>]
#
#   <input>  : step 6 (remote) output (parquet/csv) -- when launched by
#              sbatch_step6_remote_test.sh's own auto-chain, this is that
#              run's own output parquet. Standalone default below points at
#              a plausible manual fallback, same convention as step6's own.
#   <model>  : remote model identifier -- defaults to MODEL below.
# =============================================================================

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO

# I/O
INPUT=${1:-"${WORKDIR}/data/output/step6_remote_merged/results.parquet"}
OUTPUT_BASE=${WORKDIR}/data/output/step7_remote
TEXT_COL=text
N_ROWS=0        # 0 = toutes les lignes ; mettre ex. 20 pour un essai rapide

# Model / backend
MODEL_PATH=${2:-"swiss-ai/Apertus-v1.5-70B"}
BACKEND=litellm
API_BASE=${API_BASE:-"https://litellm.dcsr.unil.ch/v1"}
API_KEY_ENV=UNIL_LITELLM_API_KEY
CONCURRENCY=${CONCURRENCY:-4}  # 2026-12-08: same default as every other remote step script
DISABLE_THINKING=${DISABLE_THINKING:-0}  # see sbatch_step3_remote_test.sh's header comment

# Inference (single pass -- no verify pass for v1, see the script's own
# docstring). MAX_INPUT_TOKENS matches step3's (not step6's smaller 16384):
# this step re-reads the full article, same as step6, and step3's larger
# margin was deliberately chosen for the queue of very long articles (up to
# ~373k characters observed) -- no reason for step7 to risk truncating those
# articles any more than step3 already decided not to.
BATCH_SIZE=4
MAX_NEW_TOKENS=280      # 1-2 sentence explanation + 9 fixed "CATEGORY: YES/NO" lines
                        # (2026-12-08: bumped from 220/7-category budget after
                        # Maxime's v2 taxonomy added 2 more categories -- longer
                        # names like ACCEPTANCE_OF_RESPONSIBILITY cost a few more
                        # tokens each too; see src/step3_array's own documented
                        # lesson on cutting this too close: a tight budget can
                        # push the final answer out of the generation window
                        # before it's even written)
MAX_INPUT_TOKENS=24576
TEMPERATURE=0.0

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

echo "=== RUN CONFIG (remote/litellm, CPU-only) ==="
echo "HOST=$(hostname) PARTITION=${SLURM_JOB_PARTITION:-<unset>} JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "DATE=$(date -Is)"
echo "INPUT=${INPUT} | OUTPUT_BASE=${OUTPUT_BASE} | TEXT_COL=${TEXT_COL} | N_ROWS=${N_ROWS}"
echo "BACKEND=${BACKEND} | MODEL_PATH=${MODEL_PATH} | API_BASE=${API_BASE} | CONCURRENCY=${CONCURRENCY} | DISABLE_THINKING=${DISABLE_THINKING}"
echo "BATCH=${BATCH_SIZE} | MAX_NEW_TOKENS=${MAX_NEW_TOKENS} | MAX_INPUT_TOKENS=${MAX_INPUT_TOKENS} | TEMP=${TEMPERATURE}"

DISABLE_THINKING_FLAG=()
if [[ "${DISABLE_THINKING}" == "1" ]]; then
    DISABLE_THINKING_FLAG=(--disable_thinking)
fi

python scripts/step7_response_strategy.py \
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
  --task_id 0 \
  --num_tasks 1 \
  "${DISABLE_THINKING_FLAG[@]}"

echo "Job finished."
echo ""
echo "[pipeline] step7 (response strategy) is the last automated stage of the"
echo "[pipeline] remote/litellm chain."
echo "[pipeline] Final dataset for analysis: ${OUTPUT_BASE}_task0_job${SLURM_JOB_ID}.parquet"
echo "[pipeline] Further analysis is done externally in Stata -- nothing more to chain."
