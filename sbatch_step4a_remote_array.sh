#!/bin/bash -l
#SBATCH --job-name=step4a_remote_array
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=68:00:00  # 2026-12-10: bumped for the 25-year/~600k-row run (was 24h, test-scale only)
#SBATCH --output=logs/step4a_remote_array_%A_%a.out
#SBATCH --error=logs/step4a_remote_array_%A_%a.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL
#SBATCH --array=0-15%4   # 2026-12-10: 16 taches (was 8) pour le passage a 25 ans/~600k lignes, 4 sessions actives max -- voir
                        # sbatch_step3_remote_array.sh pour l'explication
                        # complete du mecanisme (throttle %K, scontrol
                        # update ArrayTaskThrottle pour changer a chaud).

# module/dcsrsoft scripts reference unset vars internally, so -u must stay
# off until after they load (same fix/comment as sbatch_step3_remote_test.sh).
set -eo pipefail

# =============================================================================
# step4a via the UNIL litellm proxy (UNIL-CI / CSCS-hosted models), CPU only.
#
# 2026-12-09 -- ARRAY VERSION, created at Maxime's request once step4a's
# single-job run failed ~2h in on a transient network timeout (see
# src/client_remote.py's 2026-12-09 changelog entry for that fix) and running
# this step as 8 smaller parallel chunks instead of 1 long job looked worth
# doing anyway, for both speed (4 chunks in flight at once) and blast radius
# (one chunk's failure no longer risks losing the whole step's progress).
# Same array+throttle+merge mechanism as sbatch_step3_remote_array.sh -- see
# that script's header comment for the full design rationale. sbatch_merge_step4a_remote.sh
# is submitted by task 0 up front, with a dependency on this whole array
# succeeding, and does the merge + continues the chain.
#
# 2026-11-24 -- created at Maxime's request, once comparing Apertus-v1.5-70B
# against Apertus-8B-Instruct-2509 (local GPU) on step 3 showed the 70B
# remote model giving better results there with a broader prompt (see
# src/step3_prompts_remote.py's module docstring). This is the step4a
# counterpart of sbatch_step3_remote_test.sh: no GPU allocation needed at
# all, the model runs remotely, this job only sends HTTP requests.
# Everything else -- pass 1 (draft), the retry/force ladder, pass 2
# ("forced re-search"), pass 3 (pass-2 coherence check, logit-probing) -- is
# EXACTLY the same step4a script used on CURNAGL's GPU partition
# (sbatch_step4a_array.sh); only the --backend/--model_path/--api_* args
# differ, plus pass 1/pass 2's prompt module (src/step4a_prompts_remote.py,
# a byte-identical duplicate of src/step4a_prompts.py as of its creation --
# see that file's own module docstring). Pass 3's prompt module
# (src/step4a_pass2_coherence_logit_prompts.py) is SHARED, unchanged,
# regardless of backend.
#
# 2026-11-24 addition: pass "1.5" (pass1 coherence check, logit-probing,
# src/step4a_pass1_coherence_logit_prompts.py) -- see
# scripts/step4a_source_attribution.py's own module docstring for the full
# diagnosis/rationale. Runs BEFORE pass 2, directly on
# source_attribution_draft. This pass is gated STRICTLY to --backend
# litellm inside the script itself (it is a no-op for
# sbatch_step4a_array.sh's GPU/vllm/transformers path regardless of any
# flag here), so this sbatch file needs no conditional for that -- the
# PASS1_COHERENCE_*/SKIP_PASS1_COHERENCE knobs below only ever take effect
# on this remote run.
#
# 2026-11-24, same day: DISABLED BY DEFAULT (SKIP_PASS1_COHERENCE now
# defaults to 1, not 0) after job20943266 showed a mixed-to-negative
# signal -- of the 9 rows it corrected, only 2 moved toward gold while 4
# moved away, because the check trusts pass 1's own justification text,
# which is sometimes itself an incomplete retrieval (missed the real
# outside voice) rather than an unreliable bare word. See
# scripts/step4a_source_attribution.py's own module docstring for the
# full writeup. The mechanism is kept in the codebase, off by default,
# in case more data changes this picture.
#
# API key: read from a .env file at the repo root (UNIL_LITELLM_API_KEY=...)
# -- see sbatch_step3_remote_test.sh's header comment for the full
# .env/gitignore convention, unchanged here.
#
# Output goes to its OWN directory (data/output/step4a_remote/), never
# data/output/step4a/, so this never collides with or gets confused for a
# real GPU/local run.
#
# Auto-chain: this script's own result is handed straight to
# sbatch_step4b_logit_remote_test.sh at the end (see the bottom of this
# file) -- same re-creation of the classic pipeline's merge-script auto-
# chain (sbatch_merge_step4a.sh's own `sbatch sbatch_step4b_logit_array.sh
# ...` line), just without the array/merge indirection since this is
# already a single job producing a single output file.
#
# 2026-12-07 -- DISABLE_THINKING (env var, default 0) added: some remote
# models (e.g. qwen3.8-flash-next) emit an internal reasoning/"thinking"
# block before their real answer, which breaks both this step's generation
# calls and, where it has one, its logit-probing pass (see
# src/client_remote.py's module docstring CAVEAT #3 and its 2026-12-07
# changelog entry, and scripts/check_remote_api_models.py). Set
# DISABLE_THINKING=1 before `sbatch` (e.g. `DISABLE_THINKING=1 sbatch
# sbatch_step4a_remote_test.sh ... qwen3.8-flash-next`) to send chat_template_kwargs=
# {"enable_thinking": false} with every request. Apertus doesn't need
# this -- leave it at 0 (the default) for that model. Propagates
# automatically to every chained step below, same as CONCURRENCY already
# does.
#
# Usage:
#   sbatch sbatch_step4a_remote_test.sh [<input>] [<model>]
#
#   <input>  : step 3 (remote) output (parquet/csv) -- when launched by
#              sbatch_step3_remote_test.sh's own auto-chain, this is that
#              run's own output parquet. Standalone default below points at
#              a plausible manual fallback.
#   <model>  : remote model identifier -- defaults to MODEL below, and is
#              passed through unchanged to the next chained step too, so
#              the whole pipeline run uses ONE consistent model end to end.
# =============================================================================

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO

# I/O
INPUT=${1:-"${WORKDIR}/data/output/step3_remote_merged/results.parquet"}
OUTPUT_BASE=${WORKDIR}/data/output/step4a_remote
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

# Inference: pass 1 (draft) -- same meaning/defaults as
# sbatch_step4a_array.sh's pass 1 (--batch_size is unused by the litellm
# backend but still required by the script's argparse, so it's passed
# through harmlessly).
BATCH_SIZE=4
MAX_NEW_TOKENS=140
MAX_INPUT_TOKENS=16384
TEMPERATURE=0.0

# Pass 1 retries + last-resort force -- same as the GPU run.
DRAFT_MAX_RETRIES=2
RETRY_TEMPERATURE=0.4

# Pass "1.5" ("pass1 coherence check", logit-probing, 2026-11-24) --
# --backend litellm ONLY, see src/step4a_pass1_coherence_logit_prompts.py
# and scripts/step4a_source_attribution.py's own module docstring. Runs
# BEFORE pass 2 below, directly on source_attribution_draft.
PASS1_COHERENCE_CANDIDATE_LETTERS=A,B
PASS1_COHERENCE_BATCH_SIZE=32
PASS1_COHERENCE_CHECKPOINT_EVERY=200
PASS1_COHERENCE_THRESHOLD=${PASS1_COHERENCE_THRESHOLD:-0.5}
PASS1_COHERENCE_MARGIN=${PASS1_COHERENCE_MARGIN:-0.15}
# 2026-11-24: disabled by DEFAULT (Maxime's decision) -- see
# scripts/step4a_source_attribution.py's own module docstring for the full
# rationale. Pass SKIP_PASS1_COHERENCE=0 as an env var (e.g.
# `SKIP_PASS1_COHERENCE=0 sbatch sbatch_step4a_remote_test.sh ...`) to
# re-enable it for a one-off test if the mechanism is revisited later.
SKIP_PASS1_COHERENCE=${SKIP_PASS1_COHERENCE:-1}

# Pass 2 ("forced re-search") -- same as the GPU run.
VERIFY_BATCH_SIZE=8
VERIFY_MAX_NEW_TOKENS=250
VERIFY_MAX_INPUT_TOKENS=16384
VERIFY_TEMPERATURE=0.0
SKIP_PASS2=${SKIP_PASS2:-0}

# Pass 3 ("pass2 coherence check", logit-probing) -- same as the GPU run.
# Uses client.logprob_many, same as step3's validation pass -- already
# confirmed working against this proxy once a valid key is in place.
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

# -- Auto-chain : la tache 0 soumet le merge des le depart (SLURM attend que
# TOUTES les taches de l'array reussissent avant de le lancer) --
if [[ "${SLURM_ARRAY_TASK_ID:-}" == "0" ]]; then
    sbatch --dependency=afterok:${SLURM_ARRAY_JOB_ID} \
        "${WORKDIR}/sbatch_merge_step4a_remote.sh" "${SLURM_ARRAY_JOB_ID}" "${MODEL_PATH}"
    echo "[chain] Submitted sbatch_merge_step4a_remote.sh (dependency: afterok:${SLURM_ARRAY_JOB_ID})"
fi

echo "=== RUN CONFIG (remote/litellm, CPU-only) ==="
echo "HOST=$(hostname) PARTITION=${SLURM_JOB_PARTITION:-<unset>} JOB_ID=${SLURM_JOB_ID:-<unset>}"
echo "DATE=$(date -Is)"
echo "INPUT=${INPUT} | OUTPUT_BASE=${OUTPUT_BASE} | TEXT_COL=${TEXT_COL} | N_ROWS=${N_ROWS}"
echo "BACKEND=${BACKEND} | MODEL_PATH=${MODEL_PATH} | API_BASE=${API_BASE} | CONCURRENCY=${CONCURRENCY} | DISABLE_THINKING=${DISABLE_THINKING}"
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

DISABLE_THINKING_FLAG=()
if [[ "${DISABLE_THINKING}" == "1" ]]; then
    DISABLE_THINKING_FLAG=(--disable_thinking)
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
  --num_tasks         "$NUM_TASKS" \
  "${SKIP_PASS1_COHERENCE_FLAG[@]}" \
  "${SKIP_PASS2_FLAG[@]}" \
  "${SKIP_COHERENCE_FLAG[@]}" \
  "${DISABLE_THINKING_FLAG[@]}"

echo "Tache ${SLURM_ARRAY_TASK_ID} terminee."
