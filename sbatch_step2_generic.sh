#!/bin/bash -l
#SBATCH --job-name=step2_clean_generic
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/step2_generic_%j.out
#SBATCH --error=logs/step2_generic_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

set -eo pipefail

# Logs écrits immédiatement dans le .out (sinon Python les garde en mémoire)
export PYTHONUNBUFFERED=1

REPO_DIR="/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO"
cd "${REPO_DIR}"

mkdir -p logs data/processed

# module/dcsrsoft scripts reference unset vars internally, so -u must stay off until after they load
module purge
dcsrsoft use 20241118
module load python/3.12.1

set -u
source .venv/bin/activate

python --version
which python

# Usage:
#   sbatch sbatch_step2_generic.sh [<input_parquet_or_csv>]
#
# If the input path is omitted, falls back to the pointer left by
# sbatch_download_generic.sh (data/input/.last_download_generic).
INPUT=${1:-""}
if [[ -z "$INPUT" ]]; then
    DOWNLOAD_POINTER="${REPO_DIR}/data/input/.last_download_generic"
    if [[ -f "$DOWNLOAD_POINTER" ]]; then
        INPUT="$(cat "$DOWNLOAD_POINTER")"
        echo "[INFO] Pas d'input fourni — utilisation du dernier download générique: ${INPUT}"
    else
        echo "[ERROR] Pas d'input fourni et aucun pointeur ${DOWNLOAD_POINTER} trouvé." >&2
        echo "[ERROR] Usage: sbatch sbatch_step2_generic.sh <input_parquet_or_csv>" >&2
        exit 1
    fi
fi

if [[ ! -f "$INPUT" ]]; then
    echo "[ERROR] Fichier introuvable : ${INPUT}" >&2
    exit 1
fi

# Sortie : dossier propre à ce job (data/processed/step2_generic_job<ID>/), qui
# contient step2_clean_generic.{parquet,csv}, keywords_reference_generic.csv et
# step2_target_counts_generic.csv. data/processed/.last_step2_generic pointe
# sur le parquet.
OUTDIR="${REPO_DIR}/data/processed/step2_generic_job${SLURM_JOB_ID}"
python scripts/step2_clean_targets_generic.py \
  --input      "$INPUT" \
  --output_dir "$OUTDIR" \
  --workers    "${SLURM_CPUS_PER_TASK:-1}"

echo "Job finished."

# ── Auto-chain ─────────────────────────────────────────────────────────────────
STEP2_POINTER="${REPO_DIR}/data/processed/.last_step2_generic"
if [[ ! -f "$STEP2_POINTER" ]]; then
    echo "[ERROR] Pointeur step2 générique introuvable : ${STEP2_POINTER}" >&2
    exit 1
fi
STEP2_FILE="$(cat "$STEP2_POINTER")"
sbatch "${REPO_DIR}/sbatch_step3_generic_remote_test.sh" "${STEP2_FILE}"
echo "[chain] → sbatch_step3_generic_remote_test.sh submitted (input: ${STEP2_FILE})"
