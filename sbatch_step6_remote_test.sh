#!/bin/bash -l
#SBATCH --job-name=step6_remote_test
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/step6_remote_test_%j.out
#SBATCH --error=logs/step6_remote_test_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# module/dcsrsoft scripts reference unset vars internally, so -u must stay
# off until after they load (same fix/comment as sbatch_step3_remote_test.sh).
set -eo pipefail

# =============================================================================
# step6 (admin response detection) via the UNIL litellm proxy (UNIL-CI /
# CSCS-hosted models), CPU only.
#
# 2026-11-24 -- created at Maxime's request, once comparing Apertus-v1.5-70B
# against Apertus-8B-Instruct-2509 (local GPU) on step 3 showed the 70B
# remote model giving better results there with a broader prompt (see
# src/step3_prompts_remote.py's module docstring). This is the step6
# counterpart of sbatch_step3_remote_test.sh: no GPU allocation needed at
# all, the model runs remotely, this job only sends HTTP requests.
# Everything else is EXACTLY the same step6 script used on CURNAGL's GPU
# partition (sbatch_step6_array.sh); only the --backend/--model_path/
# --api_* args differ, plus the prompt module
# (src/step6_prompts_remote.py, a byte-identical duplicate of
# src/step6_prompts.py as of its creation -- see that file's own module
# docstring). Pass 2 is removed in both the classic and remote paths (see
# scripts/step6_admin_response.py's own module docstring) -- this is a
# single, draft-only LLM call per eligible row.
#
# API key: read from a .env file at the repo root (UNIL_LITELLM_API_KEY=...)
# -- see sbatch_step3_remote_test.sh's header comment for the full
# .env/gitignore convention, unchanged here.
#
# Output goes to its OWN directory (data/output/step6_remote/), never
# data/output/step6/, so this never collides with or gets confused for a
# real GPU/local run.
#
# 2026-12-08 -- no longer the last stage: auto-chains into the new
# sbatch_step7_remote_test.sh (response strategy typology, runs only on
# admin_response == "YES" rows) -- see that script and
# src/step7_prompts_remote.py for the new step itself.
#
# 2026-12-07 -- DISABLE_THINKING (env var, default 0) added: some remote
# models (e.g. qwen3.8-flash-next) emit an internal reasoning/"thinking"
# block before their real answer, which breaks both this step's generation
# calls and, where it has one, its logit-probing pass (see
# src/client_remote.py's module docstring CAVEAT #3 and its 2026-12-07
# changelog entry, and scripts/check_remote_api_models.py). Set
# DISABLE_THINKING=1 before `sbatch` (e.g. `DISABLE_THINKING=1 sbatch
# sbatch_step6_remote_test.sh ... qwen3.8-flash-next`) to send chat_template_kwargs=
# {"enable_thinking": false} with every request. Apertus doesn't need
# this -- leave it at 0 (the default) for that model. Propagates
# automatically to every chained step below, same as CONCURRENCY already
# does.
#
# 2026-12-10 -- ABLATE_SOURCE (env var, default 0) added: experimental/
# ablation flag for a question Maxime raised about reordering the pipeline
# to step3 -> step6 -> step7 -> step4a -> step4b -> step5 for the 25-year
# run, to get admin_response==YES rows through step7 without waiting for
# step4a/4b to run on everything first. step6's (and step7's) prompt opens
# with "... criticised by {source} ..." where {source} is built from step
# 4a's source_attribution + step 4b's source_category (see
# src/step6_prompts_remote.py's _source_phrase) -- reordering would mean
# that phrase is ALWAYS the "an unspecified source" fallback, for every
# row, instead of the real one. Set ABLATE_SOURCE=1 before `sbatch` to
# simulate exactly that on THIS run's real input (step4a/4b already ran,
# so source_attribution/source_category exist -- this just ignores them),
# so the resulting admin_response can be compared against the Gold set
# (1300 rows) to measure the cost of reordering before committing to it.
# Writes to its own output_base (data/output/step6_remote_ablate_source,
# never data/output/step6_remote) so it can never collide with or resume
# into a real run's checkpoint, and does NOT auto-chain into step7 (no
# Gold to check that against anyway) -- see the auto-chain section below.
# Never set this for a production run.
#
# Usage:
#   sbatch sbatch_step6_remote_test.sh [<input>] [<model>]
#
#   <input>  : step 5 (remote) output (parquet/csv) -- when launched by
#              sbatch_step5_remote_test.sh's own auto-chain, this is that
#              run's own output parquet. Standalone default below points at
#              a plausible manual fallback.
#   <model>  : remote model identifier -- defaults to MODEL below.
# =============================================================================

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO

# I/O
INPUT=${1:-"${WORKDIR}/data/output/step5_remote_merged/results.parquet"}
ABLATE_SOURCE=${ABLATE_SOURCE:-0}  # see header comment above (2026-12-10 entry)
if [[ "${ABLATE_SOURCE}" == "1" ]]; then
    # separate output path on purpose: never share a checkpoint/output_base
    # with a real step6_remote run, so an ablation test can't be mistaken
    # for, resumed into, or silently merged with production output.
    OUTPUT_BASE=${WORKDIR}/data/output/step6_remote_ablate_source
else
    OUTPUT_BASE=${WORKDIR}/data/output/step6_remote
fi
TEXT_COL=text
N_ROWS=0        # 0 = toutes les lignes ; mettre ex. 20 pour un essai rapide

# Model / backend
MODEL_PATH=${2:-"swiss-ai/Apertus-v1.5-70B"}
BACKEND=litellm
API_BASE=${API_BASE:-"https://litellm.dcsr.unil.ch/v1"}
API_KEY_ENV=UNIL_LITELLM_API_KEY
CONCURRENCY=${CONCURRENCY:-4}  # 2026-12-08: lowered from 16 to 4 per UNIL's direct feedback (see sbatch_step3_remote_test.sh's comment for the full context)
DISABLE_THINKING=${DISABLE_THINKING:-0}  # see header comment above

# Inference -- same meaning/defaults as sbatch_step6_array.sh's pass 1
# (--batch_size is unused by the litellm backend but still required by the
# script's argparse, so it's passed through harmlessly).
BATCH_SIZE=4
MAX_NEW_TOKENS=150
MAX_INPUT_TOKENS=16384
TEMPERATURE=0.0

# Pass 2 (verify, kept in the CLI for parity with the GPU script but never
# called -- see scripts/step6_admin_response.py's own module docstring).
VERIFY_BATCH_SIZE=16
VERIFY_MAX_NEW_TOKENS=40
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
echo "BACKEND=${BACKEND} | MODEL_PATH=${MODEL_PATH} | API_BASE=${API_BASE} | CONCURRENCY=${CONCURRENCY} | DISABLE_THINKING=${DISABLE_THINKING} | ABLATE_SOURCE=${ABLATE_SOURCE}"
echo "BATCH=${BATCH_SIZE} | MAX_NEW_TOKENS=${MAX_NEW_TOKENS} | MAX_INPUT_TOKENS=${MAX_INPUT_TOKENS} | TEMP=${TEMPERATURE}"
echo "VERIFY_BATCH=${VERIFY_BATCH_SIZE} | VERIFY_MAX_NEW_TOKENS=${VERIFY_MAX_NEW_TOKENS} | VERIFY_MAX_INPUT_TOKENS=${VERIFY_MAX_INPUT_TOKENS} | VERIFY_TEMP=${VERIFY_TEMPERATURE}"

DISABLE_THINKING_FLAG=()
if [[ "${DISABLE_THINKING}" == "1" ]]; then
    DISABLE_THINKING_FLAG=(--disable_thinking)
fi

ABLATE_SOURCE_FLAG=()
if [[ "${ABLATE_SOURCE}" == "1" ]]; then
    ABLATE_SOURCE_FLAG=(--ablate_source)
fi

python scripts/step6_admin_response.py \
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
  "${DISABLE_THINKING_FLAG[@]}" \
  "${ABLATE_SOURCE_FLAG[@]}"

echo "Job finished."

# -- Auto-chain -----------------------------------------------------------------
# 2026-12-08: step7 (response strategy typology) runs only on this run's own
# admin_response == "YES" rows -- same single-job-to-single-job handoff
# pattern as step3 -> step4a (this script's own output IS already the one
# file step7 needs, since --task_id 0 --num_tasks 1 means there is no array
# to merge).
OUTPUT_PARQUET="${OUTPUT_BASE}_task0_job${SLURM_JOB_ID}.parquet"
if [[ "${ABLATE_SOURCE}" == "1" ]]; then
    # 2026-12-10: an ablation test run is only meant to answer "does the
    # {source} phrase matter for step6", which the Gold comparison alone
    # answers -- step7 has no Gold to check it against, so don't spend the
    # extra API calls/time chaining into it automatically. Chain by hand
    # (same command as below, output path unchanged) if you decide you do
    # want to eyeball step7 under ablation too.
    echo "[chain] ABLATE_SOURCE=1 -- NOT auto-chaining to sbatch_step7_remote_test.sh"
    echo "[chain] (no Gold to compare step7 against anyway). Output: ${OUTPUT_PARQUET}"
    echo "[chain] Chain manually if needed: sbatch sbatch_step7_remote_test.sh ${OUTPUT_PARQUET} ${MODEL_PATH}"
elif [[ -f "$OUTPUT_PARQUET" ]]; then
    sbatch "${WORKDIR}/sbatch_step7_remote_test.sh" "${OUTPUT_PARQUET}" "${MODEL_PATH}"
    echo "[chain] -> sbatch_step7_remote_test.sh submitted (input: ${OUTPUT_PARQUET})"
else
    echo "[chain] WARNING: expected output ${OUTPUT_PARQUET} not found -- NOT chaining to"
    echo "[chain] sbatch_step7_remote_test.sh. Check the log above for errors and, if the run"
    echo "[chain] actually succeeded under a different path, chain manually:"
    echo "[chain]   sbatch sbatch_step7_remote_test.sh <path> ${MODEL_PATH}"
fi
