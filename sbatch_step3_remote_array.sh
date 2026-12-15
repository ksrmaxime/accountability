#!/bin/bash -l
#SBATCH --job-name=step3_remote_array
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=68:00:00  # 2026-12-10: bumped for the 25-year/~600k-row run (was 24h, test-scale only)
#SBATCH --output=logs/step3_remote_array_%A_%a.out
#SBATCH --error=logs/step3_remote_array_%A_%a.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL
#SBATCH --array=0-31%4   # 2026-12-10: 32 taches (was 8) pour le passage a 25 ans/~600k
                        # lignes -- step3 tourne sur l'INTEGRALITE du dataset (seul step
                        # dans ce cas), d'ou le plus gros nombre de taches ici. 4 actives
                        # en meme temps max -- voir le bloc NUM_TASKS/throttle plus bas.

set -eo pipefail

# =============================================================================
# step3 via le proxy litellm de l'UNIL, en S-batch ARRAY (CPU only).
#
# 2026-12-08 -- cree a la demande de Maxime pour deux raisons liees :
#
# 1) Le futur passage a l'echelle (25 ans de donnees, ~600k lignes) ne pourra
#    PAS tenir dans un seul job -- la limite SLURM de Curnagl est de 3 jours
#    (--time max 3-00:00:00) par job, et un seul job remote_test.sh sur 600k
#    lignes depasserait tres largement ca. Il faut donc, de toute facon,
#    decouper en plusieurs taches -- exactement comme le fait deja
#    sbatch_step3_array.sh (GPU) pour le pipeline local Apertus 8B. Ce script
#    est l'equivalent CPU/API de ce meme mecanisme : chaque tache d'array lit
#    l'INTEGRALITE du fichier d'entree et ne traite que sa propre tranche
#    (via --num_tasks + SLURM_ARRAY_TASK_ID, lu automatiquement par
#    scripts/step3_criticism_detection.py -- aucun pre-decoupage de fichier
#    necessaire). La tache 0 soumet automatiquement le merge
#    (sbatch_merge_step3_remote.sh) des le depart, avec une dependance
#    afterok sur l'ARRAY_JOB_ID entier -- il attend que TOUTES les taches
#    aient reussi avant de tourner.
#
# 2) Le contact UNIL a prevenu que le nombre de "sessions" (= connexions/
#    process distincts tapant le proxy en parallele) ne doit PAS dependre de
#    la disponibilite CPU de Curnagl : si on laisse SLURM lancer autant de
#    taches d'array que de CPU libres, le nombre de requetes simultanees
#    envoyees a l'API varierait au gre de la charge du cluster -- jamais ce
#    qu'on veut. La solution est le suffixe "%K" de --array ci-dessus
#    (--array=0-7%4) : SLURM plafonne alors STRICTEMENT a K taches actives en
#    meme temps, quelle que soit la disponibilite reelle du cluster (si plus
#    de CPU sont libres, SLURM ne les utilise pas pour autant ; si moins de K
#    CPU sont libres, on a juste moins de K taches actives, jamais plus).
#    Chaque tache active = 1 "session" au sens du contact UNIL ; avec
#    CONCURRENCY=4 (sa recommandation du 2026-12-08, voir plus bas) et %4, on
#    a au plus 4 sessions x 4 = 16 requetes HTTP simultanees vers le proxy.
#
#    Pour changer le nombre de sessions actives SANS resoumettre (ex.
#    repasser a 2 sessions le jour, 4 la nuit, sur un array deja lance) :
#        scontrol update ArrayTaskThrottle=2 JobId=<ARRAY_JOB_ID>
#
#    Pour changer le NOMBRE TOTAL de taches (ex. passer a l'echelle des 600k
#    lignes), surcharger NUM_TASKS (env var, juste en dessous) ET le --array
#    de la ligne de commande sbatch ENSEMBLE (ils doivent rester coherents,
#    SLURM ne lit pas NUM_TASKS tout seul) :
#        NUM_TASKS=64 sbatch --array=0-63%4 sbatch_step3_remote_array.sh <input> qwen3.8-flash-next
#    (exemple pour aller encore plus loin que le defaut 32 ci-dessous si besoin)
#
# Prerequis : la cle API UNIL_LITELLM_API_KEY dans .env a la racine du repo
# (voir sbatch_step3_remote_test.sh pour le detail -- identique ici).
#
# Usage (identique a sbatch_step3_remote_test.sh pour les 2 arguments) :
#   NUM_TASKS=32 sbatch --array=0-31%4 sbatch_step3_remote_array.sh [<input>] [<model>]
#
#   <input>  : step 2 output (parquet/csv) -- defaut : meme pointeur
#              data/processed/.last_step2 que les autres scripts.
#   <model>  : identifiant du modele remote -- defaut : MODEL_PATH ci-dessous.
# =============================================================================

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO

# I/O
INPUT=${1:-"$(cat "${WORKDIR}/data/processed/.last_step2" 2>/dev/null || echo "${WORKDIR}/data/processed/step2_clean_GOLD800.parquet")"}
OUTPUT_BASE=${WORKDIR}/data/output/step3_remote
TEXT_COL=text
N_ROWS=0        # 0 = toutes les lignes (de la tranche de cette tache)

# Model / backend
MODEL_PATH=${2:-"qwen3.8-flash-next"}
BACKEND=litellm
API_BASE=${API_BASE:-"https://litellm.dcsr.unil.ch/v1"}
API_KEY_ENV=UNIL_LITELLM_API_KEY
# 2026-12-08 -- CONCURRENCY par defaut baisse de 16 a 4 : retour du contact
# UNIL le 2026-12-08 ("peut-etre que 16 c'est un peu agressif pour cette
# infrastructure, je tenterais 4"). Ce chiffre est desormais la concurrency
# PAR SESSION (= par tache d'array) ; le nombre de sessions actives en
# parallele est controle separement par le throttle %K de --array plus haut.
CONCURRENCY=${CONCURRENCY:-1}  # 2026-12-15: baisse de 4 a 1 (les 4 sessions %4 en
# parallele ne changent pas) suite au retour direct du contact UNIL -- son message du
# 2026-12-15 juge le concurrency=4 actuel "un peu trop agressif" pour l'infra partagee
# (impact sur la reactivite des autres utilisateurs) et demande de passer a 1 pour le
# prochain batch de traitement. Pas d'urgence de son cote, et sans effet sur un batch
# deja soumis (SLURM fige le script au moment du sbatch, et le process Python en cours
# a deja fixe sa taille de ThreadPoolExecutor au demarrage) -- ne s'applique qu'aux
# prochaines soumissions sbatch.
DISABLE_THINKING=${DISABLE_THINKING:-1}  # 2026-12-10: default flipped 0->1 -- the model default on this script is now qwen3.8-flash-next (a "thinking" model: WITHOUT this, chat_many returns content=None and logprob_many reads the reasoning instead of the real answer -- see src/client_remote.py's module docstring CAVEAT #3 and its 2026-12-07 changelog entry). Override to 0 only if this script is ever pointed at a non-thinking model.

# NUM_TASKS doit correspondre au nombre de taches dans --array (ici 8 = 0-7).
# Surchargeable : voir le commentaire throttle plus haut pour le garder
# coherent avec le --array passe en ligne de commande.
NUM_TASKS=${NUM_TASKS:-32}  # 2026-12-10: 32 (was 8), coherent avec --array=0-31%4 ci-dessus

# Inference -- identique a sbatch_step3_remote_test.sh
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

# -- Auto-chain : la tache 0 soumet le merge des le depart (SLURM attend que
# TOUTES les taches de l'array reussissent avant de le lancer, grace a
# --dependency=afterok sur l'ARRAY_JOB_ID entier) --
if [[ "${SLURM_ARRAY_TASK_ID:-}" == "0" ]]; then
    sbatch --dependency=afterok:${SLURM_ARRAY_JOB_ID} \
        "${WORKDIR}/sbatch_merge_step3_remote.sh" "${SLURM_ARRAY_JOB_ID}" "${MODEL_PATH}"
    echo "[chain] Submitted sbatch_merge_step3_remote.sh (dependency: afterok:${SLURM_ARRAY_JOB_ID})"
fi

echo "=== SLURM ARRAY (remote/litellm, CPU-only) ==="
echo "ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID:-<unset>} TASK_ID=${SLURM_ARRAY_TASK_ID:-<unset>}"
echo "HOST=$(hostname) PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "DATE=$(date -Is)"
echo "INPUT=${INPUT} | OUTPUT_BASE=${OUTPUT_BASE} | TEXT_COL=${TEXT_COL} | N_ROWS=${N_ROWS} | NUM_TASKS=${NUM_TASKS}"
echo "BACKEND=${BACKEND} | MODEL_PATH=${MODEL_PATH} | API_BASE=${API_BASE} | CONCURRENCY=${CONCURRENCY} | DISABLE_THINKING=${DISABLE_THINKING}"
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

DISABLE_THINKING_FLAG=()
if [[ "${DISABLE_THINKING}" == "1" ]]; then
    DISABLE_THINKING_FLAG=(--disable_thinking)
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
  --num_tasks         "$NUM_TASKS" \
  "${SKIP_VALIDATION_FLAG[@]}" \
  "${VALIDATION_THRESHOLD_NO_TO_YES_FLAG[@]}" \
  "${DISABLE_THINKING_FLAG[@]}"
  # --task_id est lu automatiquement depuis SLURM_ARRAY_TASK_ID

echo "Tache ${SLURM_ARRAY_TASK_ID} terminee."
