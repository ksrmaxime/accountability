#!/bin/bash -l
#SBATCH --job-name=step5_remote_test
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/step5_remote_test_%j.out
#SBATCH --error=logs/step5_remote_test_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# module/dcsrsoft scripts reference unset vars internally, so -u must stay
# off until after they load (same fix/comment as sbatch_step3_remote_test.sh).
set -eo pipefail

# =============================================================================
# step5 (content type classification) via the UNIL litellm proxy (UNIL-CI /
# CSCS-hosted models), CPU only.
#
# 2026-11-24 -- created at Maxime's request, once comparing Apertus-v1.5-70B
# against Apertus-8B-Instruct-2509 (local GPU) on step 3 showed the 70B
# remote model giving better results there with a broader prompt (see
# src/step3_prompts_remote.py's module docstring). This is the step5
# counterpart of sbatch_step3_remote_test.sh: no GPU allocation needed at
# all, the model runs remotely, this job only sends HTTP requests.
# Everything else is EXACTLY the same step5 script used on CURNAGL's GPU
# partition (sbatch_step5_array.sh); only the --backend/--model_path/
# --api_* args differ, plus the prompt module
# (src/step5_prompts_remote.py, a byte-identical duplicate of
# src/step5_prompts.py as of its creation -- see that file's own module
# docstring). Pass 2 is removed in both the classic and remote paths (see
# scripts/step5_content_type.py's own module docstring) -- this is a
# single, draft-only LLM call per eligible row.
#
# API key: read from a .env file at the repo root (UNIL_LITELLM_API_KEY=...)
# -- see sbatch_step3_remote_test.sh's header comment for the full
# .env/gitignore convention, unchanged here.
#
# Output goes to its OWN directory (data/output/step5_remote/), never
# data/output/step5/, so this never collides with or gets confused for a
# real GPU/local run.
#
# Auto-chain: this script's own result is handed straight to
# sbatch_step6_remote_test.sh at the end (see the bottom of this file) --
# same re-creation of the classic pipeline's merge-script auto-chain
# (sbatch_merge_step5.sh's own `sbatch sbatch_step6_array.sh ...` line),
# just without the array/merge indirection since this is already a single
# job producing a single output file.
#
# 2026-12-07 -- DISABLE_THINKING (env var, default 0) added: some remote
# models (e.g. qwen3.8-flash-next) emit an internal reasoning/"thinking"
# block before their real answer, which breaks both this step's generation
# calls and, where it has one, its logit-probing pass (see
# src/client_remote.py's module docstring CAVEAT #3 and its 2026-12-07
# changelog entry, and scripts/check_remote_api_models.py). Set
# DISABLE_THINKING=1 before `sbatch` (e.g. `DISABLE_THINKING=1 sbatch
# sbatch_step5_remote_test.sh ... qwen3.8-flash-next`) to send chat_template_kwargs=
# {"enable_thinking": false} with every request. Apertus doesn't need
# this -- leave it at 0 (the default) for that model. Propagates
# automatically to every chained step below, same as CONCURRENCY already
# does.
#
# Usage:
#   sbatch sbatch_step5_remote_test.sh [<input>] [<model>]
#
#   <input>  : step 4b (remote) output (parquet/csv) -- when launched by
#              sbatch_step4b_logit_remote_test.sh's own auto-chain, this is
#              that run's own output parquet. Standalone default below
#              points at a plausible manual fallback.
#   <model>  : remote model identifier -- defaults to MODEL below, and is
#              passed through unchanged to the next chained step too.
# =============================================================================

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO

# I/O
INPUT=${1:-"${WORKDIR}/data/output/step4b_logit_remote_merged/results.parquet"}
OUTPUT_BASE=${WORKDIR}/data/output/step5_remote
TEXT_COL=text
N_ROWS=0        # 0 = toutes les lignes ; mettre ex. 20 pour un essai rapide

# Model / backend
MODEL_PATH=${2:-"swiss-ai/Apertus-v1.5-70B"}
BACKEND=litellm
API_BASE=${API_BASE:-"https://litellm.dcsr.unil.ch/v1"}
API_KEY_ENV=UNIL_LITELLM_API_KEY
CONCURRENCY=${CONCURRENCY:-4}  # 2026-12-08: lowered from 16 to 4 per UNIL's direct feedback (see sbatch_step3_remote_test.sh's comment for the full context)
DISABLE_THINKING=${DISABLE_THINKING:-0}  # see header comment above

# Inference -- same meaning/defaults as sbatch_step5_array.sh's pass 1
# (--batch_size is unused by the litellm backend but still required by the
# script's argparse, so it's passed through harmlessly).
BATCH_SIZE=4
MAX_NEW_TOKENS=400  # 2026-12-04: releve de 140 a 400 -- 140 etait calibre pour les
                    # justifications courtes ("1 phrase") du pipeline local 8B (voir
                    # sbatch_step5_array.sh), mais le 70B distant ecrit des justifications
                    # bien plus longues (mediane ~540 caracteres sur job21355730, jusqu'a
                    # 826) : la generation etait tronquee AVANT que le modele n'atteigne sa
                    # conclusion POLICY/ENTITY en derniere ligne, et _find_label() (voir
                    # src/verify_utils.py) retombait alors sur un mot POLICY/ENTITY residuel
                    # du raisonnement tronque -- parfois l'oppose de la conclusion que le
                    # modele s'appretait a ecrire. Signale par Maxime en lisant les
                    # justifications du CSV de desaccord step5 ; diagnostique et corrige ici.
MAX_INPUT_TOKENS=16384
TEMPERATURE=0.0

# Pass 2 (verify, kept in the CLI for parity with the GPU script but never
# called -- see scripts/step5_content_type.py's own module docstring).
VERIFY_BATCH_SIZE=16
VERIFY_MAX_NEW_TOKENS=8
VERIFY_MAX_INPUT_TOKENS=512
VERIFY_TEMPERATURE=0.0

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
echo "VERIFY_BATCH=${VERIFY_BATCH_SIZE} | VERIFY_MAX_NEW_TOKENS=${VERIFY_MAX_NEW_TOKENS} | VERIFY_MAX_INPUT_TOKENS=${VERIFY_MAX_INPUT_TOKENS} | VERIFY_TEMP=${VERIFY_TEMPERATURE}"

DISABLE_THINKING_FLAG=()
if [[ "${DISABLE_THINKING}" == "1" ]]; then
    DISABLE_THINKING_FLAG=(--disable_thinking)
fi

python scripts/step5_content_type.py \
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
  --task_id 0 \
  --num_tasks 1 \
  "${DISABLE_THINKING_FLAG[@]}"

echo "Job finished."

# -- Auto-chain -----------------------------------------------------------------
# 2026-11-24: single-job equivalent of the classic pipeline's
# sbatch_merge_step5.sh -> `sbatch sbatch_step6_array.sh ${MERGED_PARQUET}`
# line.
OUTPUT_PARQUET="${OUTPUT_BASE}_task0_job${SLURM_JOB_ID}.parquet"
if [[ -f "$OUTPUT_PARQUET" ]]; then
    sbatch "${WORKDIR}/sbatch_step6_remote_test.sh" "${OUTPUT_PARQUET}" "${MODEL_PATH}"
    echo "[chain] -> sbatch_step6_remote_test.sh submitted (input: ${OUTPUT_PARQUET})"
else
    echo "[chain] WARNING: expected output ${OUTPUT_PARQUET} not found -- NOT chaining to"
    echo "[chain] sbatch_step6_remote_test.sh. Check the log above for errors and, if the run"
    echo "[chain] actually succeeded under a different path, chain manually:"
    echo "[chain]   sbatch sbatch_step6_remote_test.sh <path> ${MODEL_PATH}"
fi
