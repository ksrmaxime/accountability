#!/bin/bash -l
#SBATCH --job-name=step2_clean
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00  # 2026-12-10: bumped for the 25-year/~600k-row corpus (was 24h, test-scale only)
#SBATCH --output=logs/step2_%j.out
#SBATCH --error=logs/step2_%j.err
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
#   sbatch sbatch_step2.sh [<input_parquet_or_csv>]
#
# If the input path is omitted, falls back to the download pointer left by
# sbatch_download.sh (data/input/.last_download).
INPUT=${1:-""}
if [[ -z "$INPUT" ]]; then
    DOWNLOAD_POINTER="${REPO_DIR}/data/input/.last_download"
    if [[ -f "$DOWNLOAD_POINTER" ]]; then
        INPUT="$(cat "$DOWNLOAD_POINTER")"
        echo "[INFO] Pas d'input fourni — utilisation du dernier download: ${INPUT}"
    else
        echo "[ERROR] Pas d'input fourni et aucun pointeur ${DOWNLOAD_POINTER} trouvé." >&2
        echo "[ERROR] Usage: sbatch sbatch_step2.sh <input_parquet_or_csv>" >&2
        exit 1
    fi
fi

if [[ ! -f "$INPUT" ]]; then
    echo "[ERROR] Fichier introuvable : ${INPUT}" >&2
    exit 1
fi

# Sortie : dossier propre à ce job (data/processed/step2_job<ID>/), qui
# contient step2_clean.{parquet,csv}, keywords_reference.csv et
# step2_target_counts.csv. data/processed/.last_step2 pointe sur le parquet.
OUTDIR="${REPO_DIR}/data/processed/step2_job${SLURM_JOB_ID}"
python scripts/step2_clean_targets.py \
  --input      "$INPUT" \
  --output_dir "$OUTDIR" \
  --workers    "${SLURM_CPUS_PER_TASK:-1}"

echo "Job finished."

# ── Auto-chain ─────────────────────────────────────────────────────────────────
STEP2_POINTER="${REPO_DIR}/data/processed/.last_step2"
if [[ ! -f "$STEP2_POINTER" ]]; then
    echo "[ERROR] Pointeur step2 introuvable : ${STEP2_POINTER}" >&2
    exit 1
fi
STEP2_FILE="$(cat "$STEP2_POINTER")"
# 2026-12-10: was chaining to sbatch_step3_remote_test.sh (the single-job
# test script) with no model argument at all -- for the real 25-year run this
# must be the ARRAY version (the test script can't be split across the 3-day
# SLURM job limit at this scale), and the model must be explicit so this can
# never silently default to the wrong one. qwen3.8-flash-next is this run's
# model; override by exporting MODEL_PATH before `sbatch sbatch_step2.sh` if
# that ever changes.
MODEL_PATH=${MODEL_PATH:-"qwen3.8-flash-next"}
sbatch "${REPO_DIR}/sbatch_step3_remote_array.sh" "${STEP2_FILE}" "${MODEL_PATH}"
echo "[chain] → sbatch_step3_remote_array.sh submitted (input: ${STEP2_FILE}, model: ${MODEL_PATH})"
