#!/bin/bash -l
#SBATCH --job-name=step4b_logit_generic_remote_test
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/step4b_logit_generic_remote_test_%j.out
#SBATCH --error=logs/step4b_logit_generic_remote_test_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# module/dcsrsoft scripts reference unset vars internally, so -u must stay
# off until after they load (same fix/comment as sbatch_step3_remote_test.sh).
set -eo pipefail

# =============================================================================
# step4b (logit-probing design, pipeline "mots-clés génériques") via the
# UNIL litellm proxy (CSCS-hosted swiss-ai/Apertus-v1.5-70B), CPU only.
#
# 2026-12-04 -- byte-identical clone of sbatch_step4b_logit_remote_test.sh,
# EXCEPT the auto-chain at the end: this is deliberately the LAST step of
# the generic-keywords pipeline. Discussion with Maxime (2026-12-04): a
# generic concept like "la bureaucratie" is not an addressable actor, so
# step5 (Policy vs Entity -- "Entity" becomes close to meaningless for an
# abstract collective noun) and especially step6 (admin_response -- nobody
# can answer "on behalf of the bureaucracy") lose the theoretical grounding
# they have for named departments/offices/councillors. This pipeline stops
# right after step4b (source_category): who criticises "the bureaucracy" /
# "public administration", and what kind of voice they are (politician,
# interest group, ordinary citizen, ...), stays a well-posed question.
#
# Output goes to its OWN directory (data/output/step4b_logit_generic_remote/),
# never data/output/step4b_logit_remote/.
#
# Usage:
#   sbatch sbatch_step4b_logit_generic_remote_test.sh [<input>] [<model>]
# =============================================================================

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO

# I/O
INPUT=${1:-"${WORKDIR}/data/output/step4a_generic_remote_merged/results.parquet"}
OUTPUT_BASE=${WORKDIR}/data/output/step4b_logit_generic_remote
TEXT_COL=text   # raw article column, read by the summary pre-pass only
N_ROWS=0

# Model / backend
MODEL_PATH=${2:-"swiss-ai/Apertus-v1.5-70B"}
BACKEND=litellm
API_BASE=${API_BASE:-"https://litellm.dcsr.unil.ch/v1"}
API_KEY_ENV=UNIL_LITELLM_API_KEY
CONCURRENCY=${CONCURRENCY:-16}

# Pre-pass "summarize" -- plain generation
SUMMARY_BATCH_SIZE=8
SUMMARY_TEMPERATURE=0.0
SUMMARY_MAX_NEW_TOKENS=220
SUMMARY_CHECKPOINT_EVERY=10

# Pass 2 (logit-probing, no generation)
BATCH_SIZE=32
MAX_INPUT_TOKENS=16384
CANDIDATE_LETTERS=A,B
CHECKPOINT_EVERY=200

# Pass 3 ("validate-and-correct", logit-probing) -- same default as the
# main pipeline's remote script: disabled (net-negative on job66672510).
VALIDATION_BATCH_SIZE=32
VALIDATION_CHECKPOINT_EVERY=200
SKIP_VALIDATION=${SKIP_VALIDATION:-1}

# Pass 3bis ("disambiguation") -- litellm-only. OFF by default (threshold 0.0).
DISAMBIGUATION_MARGIN_THRESHOLD=${DISAMBIGUATION_MARGIN_THRESHOLD:-0.0}
DISAMBIGUATION_BATCH_SIZE=${DISAMBIGUATION_BATCH_SIZE:-32}
DISAMBIGUATION_CHECKPOINT_EVERY=${DISAMBIGUATION_CHECKPOINT_EVERY:-200}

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
echo "SUMMARY_BATCH_SIZE=${SUMMARY_BATCH_SIZE} | SUMMARY_TEMPERATURE=${SUMMARY_TEMPERATURE} | SUMMARY_MAX_NEW_TOKENS=${SUMMARY_MAX_NEW_TOKENS} | SUMMARY_CHECKPOINT_EVERY=${SUMMARY_CHECKPOINT_EVERY}"
echo "BATCH_SIZE=${BATCH_SIZE} | MAX_INPUT_TOKENS=${MAX_INPUT_TOKENS} | CANDIDATE_LETTERS=${CANDIDATE_LETTERS}"
echo "VALIDATION_BATCH_SIZE=${VALIDATION_BATCH_SIZE} | VALIDATION_CHECKPOINT_EVERY=${VALIDATION_CHECKPOINT_EVERY} | SKIP_VALIDATION=${SKIP_VALIDATION}"
echo "DISAMBIGUATION_MARGIN_THRESHOLD=${DISAMBIGUATION_MARGIN_THRESHOLD} | DISAMBIGUATION_BATCH_SIZE=${DISAMBIGUATION_BATCH_SIZE} | DISAMBIGUATION_CHECKPOINT_EVERY=${DISAMBIGUATION_CHECKPOINT_EVERY}"

SKIP_VALIDATION_FLAG=()
if [[ "${SKIP_VALIDATION}" == "1" ]]; then
    SKIP_VALIDATION_FLAG=(--skip_validation)
fi

python scripts/step4b_source_category_logit.py \
  --input                    "$INPUT" \
  --output_base               "$OUTPUT_BASE" \
  --text_col                  "$TEXT_COL" \
  --n_rows                    "$N_ROWS" \
  --model_path                "$MODEL_PATH" \
  --backend                   "$BACKEND" \
  --api_base                  "$API_BASE" \
  --api_key_env               "$API_KEY_ENV" \
  --concurrency                "$CONCURRENCY" \
  --summary_batch_size        "$SUMMARY_BATCH_SIZE" \
  --summary_temperature       "$SUMMARY_TEMPERATURE" \
  --summary_max_new_tokens    "$SUMMARY_MAX_NEW_TOKENS" \
  --summary_checkpoint_every  "$SUMMARY_CHECKPOINT_EVERY" \
  --batch_size                "$BATCH_SIZE" \
  --max_input_tokens          "$MAX_INPUT_TOKENS" \
  --candidate_letters         "$CANDIDATE_LETTERS" \
  --checkpoint_every          "$CHECKPOINT_EVERY" \
  --validation_batch_size     "$VALIDATION_BATCH_SIZE" \
  --validation_checkpoint_every "$VALIDATION_CHECKPOINT_EVERY" \
  --disambiguation_margin_threshold "$DISAMBIGUATION_MARGIN_THRESHOLD" \
  --disambiguation_batch_size        "$DISAMBIGUATION_BATCH_SIZE" \
  --disambiguation_checkpoint_every  "$DISAMBIGUATION_CHECKPOINT_EVERY" \
  --task_id 0 \
  --num_tasks 1 \
  "${SKIP_VALIDATION_FLAG[@]}"

echo "Job finished."

# -- Fin de la pipeline générique -------------------------------------------
# Pas d'auto-chain ici : PAS de step5/step6 pour cette pipeline (voir le
# commentaire en tête de ce fichier et src/keywords_list_generic.py). Le
# fichier ci-dessous est le résultat final : article_id / keyword
# (Bureaucratie/Bürokratie ou Administration publique/Öffentliche
# Verwaltung) / keyword_answer (step3) / source_attribution (step4a) /
# source_category (step4b) + toutes les colonnes intermédiaires.
OUTPUT_PARQUET="${OUTPUT_BASE}_task0_job${SLURM_JOB_ID}.parquet"
if [[ -f "$OUTPUT_PARQUET" ]]; then
    echo "[done] Pipeline générique terminée -> ${OUTPUT_PARQUET}"
else
    echo "[WARNING] expected output ${OUTPUT_PARQUET} not found -- check the log above for errors." >&2
fi
