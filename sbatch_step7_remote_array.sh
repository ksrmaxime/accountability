#!/bin/bash -l
#SBATCH --job-name=step7_remote_array
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=68:00:00  # 2026-12-10: bumped for the 25-year/~600k-row run (was 24h, test-scale only)
#SBATCH --output=logs/step7_remote_array_%A_%a.out
#SBATCH --error=logs/step7_remote_array_%A_%a.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL
#SBATCH --array=0-15%4   # 2026-12-10: 16 taches (was 8) pour le passage a 25 ans/~600k lignes, 4 sessions actives max -- voir
                        # sbatch_step3_remote_array.sh pour l'explication
                        # complete du mecanisme (throttle %K, scontrol
                        # update ArrayTaskThrottle pour changer a chaud).

# module/dcsrsoft scripts reference unset vars internally, so -u must stay
# off until after they load (same fix/comment as sbatch_step3/6_remote_test.sh).
set -eo pipefail

# =============================================================================
# step7 (response strategy typology) via the UNIL litellm proxy, CPU only.
#
# 2026-12-09 -- ARRAY VERSION, created at Maxime's request once step4a's
# single-job run failed ~2h in on a transient network timeout (see
# src/client_remote.py's 2026-12-09 changelog entry for that fix) and running
# this step as 8 smaller parallel chunks instead of 1 long job looked worth
# doing anyway, for both speed (4 chunks in flight at once) and blast radius
# (one chunk's failure no longer risks losing the whole step's progress).
# Same array+throttle+merge mechanism as sbatch_step3_remote_array.sh -- see
# that script's header comment for the full design rationale. sbatch_merge_step7_remote.sh
# is submitted by task 0 up front, with a dependency on this whole array
# succeeding, and does the merge + continues the chain.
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
MODEL_PATH=${2:-"qwen3.8-flash-next"}  # 2026-12-10: was Apertus-v1.5-70B (stale default, never actually used remotely on this step -- see sbatch_step3_remote_array.sh which already defaulted correctly) -- fixed so a standalone/manual relaunch of this step can never silently fall back to the wrong model
BACKEND=litellm
API_BASE=${API_BASE:-"https://litellm.dcsr.unil.ch/v1"}
API_KEY_ENV=UNIL_LITELLM_API_KEY
CONCURRENCY=${CONCURRENCY:-1}  # 2026-12-15: baisse de 4 a 1 (les 4 sessions %4 en
# parallele ne changent pas) suite au retour direct du contact UNIL -- son message du
# 2026-12-15 juge le concurrency=4 actuel "un peu trop agressif" pour l'infra partagee
# (impact sur la reactivite des autres utilisateurs) et demande de passer a 1 pour le
# prochain batch de traitement. Pas d'urgence de son cote, et sans effet sur un batch
# deja soumis (SLURM fige le script au moment du sbatch, et le process Python en cours
# a deja fixe sa taille de ThreadPoolExecutor au demarrage) -- ne s'applique qu'aux
# prochaines soumissions sbatch.
DISABLE_THINKING=${DISABLE_THINKING:-1}  # 2026-12-10: default flipped 0->1 -- the model default on this script is now qwen3.8-flash-next (a "thinking" model: WITHOUT this, chat_many returns content=None and logprob_many reads the reasoning instead of the real answer -- see src/client_remote.py's module docstring CAVEAT #3 and its 2026-12-07 changelog entry). Override to 0 only if this script is ever pointed at a non-thinking model.
NUM_TASKS=${NUM_TASKS:-16}   # 2026-12-10: 16 (was 8) -- doit correspondre au --array passe a sbatch (0-15 = 16
                            # taches) -- voir sbatch_step3_remote_array.sh pour
                            # comment surcharger les deux ensemble.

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

# -- Auto-chain : la tache 0 soumet le merge des le depart (SLURM attend que
# TOUTES les taches de l'array reussissent avant de le lancer) --
if [[ "${SLURM_ARRAY_TASK_ID:-}" == "0" ]]; then
    sbatch --dependency=afterok:${SLURM_ARRAY_JOB_ID} \
        "${WORKDIR}/sbatch_merge_step7_remote.sh" "${SLURM_ARRAY_JOB_ID}" "${MODEL_PATH}"
    echo "[chain] Submitted sbatch_merge_step7_remote.sh (dependency: afterok:${SLURM_ARRAY_JOB_ID})"
fi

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
  --num_tasks         "$NUM_TASKS" \
  "${DISABLE_THINKING_FLAG[@]}"

echo "Tache ${SLURM_ARRAY_TASK_ID} terminee."
