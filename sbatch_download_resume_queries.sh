#!/bin/bash -l
#SBATCH --job-name=download_resume_queries
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/download_resume_queries_%j.out
#SBATCH --error=logs/download_resume_queries_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# ══════════════════════════════════════════════════════════════════════
# 2026-12-14 : outil ponctuel -- récupère le résultat de requêtes Swissdox
# DÉJÀ SOUMISES (et déjà terminées côté Swissdox) sans jamais en soumettre de
# nouvelles, pour les années où le job sbatch_download_yearly.sh d'origine a
# été annulé (scancel) avant d'avoir pu récupérer le téléchargement -- alors
# que la requête, elle, a continué de tourner et a fini normalement côté
# Swissdox (le scancel tue seulement NOTRE job SLURM, pas la requête côté
# serveur Swissdox).
#
# Écrit exactement dans la même arborescence que sbatch_download_yearly.sh
# (<CHAIN_DIR>/year_<ANNEE>/swissdox_articles_lead.{parquet,csv}), avec le
# même code (scripts/download.py --query-id ...), pour que le reste de la
# chaîne (sbatch_download_merge_years.sh, puis sbatch_download_yearly.sh pour
# les années suivantes) ne voie aucune différence avec un téléchargement fait
# "normalement".
#
# Idempotent : une année dont le fichier existe déjà est sautée (donc aucun
# risque à relister une année déjà bonne "pour être sûr").
#
# Usage :
#   sbatch sbatch_download_resume_queries.sh <CHAIN_DIR> <ANNEE1>:<QUERY_ID1> [<ANNEE2>:<QUERY_ID2> ...]
#
# Exemple (2019 et 2020, queryId trouvés via scripts/match_swissdox_queries.py) :
#   sbatch sbatch_download_resume_queries.sh \
#       data/input/download_years_chain21978596 \
#       2019:0df24211-dc37-4d90-b4f3-a81ffe12cdf3 \
#       2020:b0149835-b6ab-463c-b5b1-f3ed9bd34325
#
# Ensuite, une fois ce job terminé (voir son .out pour le résumé), reprendre
# la chaîne normalement à partir de l'année suivante :
#   sbatch sbatch_download_yearly.sh 2021 2025 <CHAIN_DIR>
# (download_merge_years.py ne réclamera plus 2019/2020 comme manquants
# puisque leurs fichiers seront déjà sur disque.)
# ═══════════════════════════════════════════════════════════

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

set -eo pipefail
export PYTHONUNBUFFERED=1

REPO_DIR="/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO"
cd "${REPO_DIR}"
mkdir -p logs

module purge
dcsrsoft use 20241118
module load python/3.12.1

set -u
source .venv/bin/activate

python --version
which python

CHAIN_DIR="${1:-}"
if [ -z "$CHAIN_DIR" ] || [ ! -d "$CHAIN_DIR" ]; then
    echo "[ERROR] Usage: sbatch sbatch_download_resume_queries.sh <CHAIN_DIR> <ANNEE1>:<QUERY_ID1> [<ANNEE2>:<QUERY_ID2> ...]" >&2
    exit 1
fi
shift

if [ "$#" -eq 0 ]; then
    echo "[ERROR] Aucune paire ANNEE:QUERY_ID fournie." >&2
    echo "[ERROR] Usage: sbatch sbatch_download_resume_queries.sh <CHAIN_DIR> <ANNEE1>:<QUERY_ID1> [<ANNEE2>:<QUERY_ID2> ...]" >&2
    exit 1
fi

export TMPDIR="/scratch/mkaiser3/tmp_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"

echo "=== Reprise de requêtes Swissdox déjà soumises (pas de nouvelle soumission) ==="
echo "JOBID=${SLURM_JOB_ID:-<unset>} HOST=$(hostname) DATE=$(date -Is)"
echo "CHAIN_DIR=${CHAIN_DIR}"
echo "Paires demandées : $*"
echo

N_OK=0
N_SKIPPED=0
N_FAILED=0

for PAIR in "$@"; do
    YEAR="${PAIR%%:*}"
    QUERY_ID="${PAIR#*:}"
    if [[ -z "$YEAR" || -z "$QUERY_ID" || "$YEAR" == "$PAIR" ]]; then
        echo "[ERROR] Paire invalide (attendu ANNEE:QUERY_ID) : '${PAIR}'" >&2
        N_FAILED=$((N_FAILED + 1))
        continue
    fi
    if ! [[ "$YEAR" =~ ^[0-9]{4}$ ]]; then
        echo "[ERROR] Année invalide dans '${PAIR}' : '${YEAR}'" >&2
        N_FAILED=$((N_FAILED + 1))
        continue
    fi

    YEAR_DIR="${CHAIN_DIR}/year_${YEAR}"
    echo "--- ${YEAR} (queryId=${QUERY_ID}) ---"

    if [ -f "${YEAR_DIR}/swissdox_articles_lead.parquet" ]; then
        echo "[INFO] ${YEAR} a déjà un fichier dans ${YEAR_DIR} -- on saute (rien à refaire)."
        N_SKIPPED=$((N_SKIPPED + 1))
        echo
        continue
    fi

    mkdir -p "$YEAR_DIR"
    if python scripts/download.py \
        --start "${YEAR}-01-01" \
        --end "${YEAR}-12-31" \
        --max-results 1000000 \
        --max-wait-hours 4 \
        --outdir "${YEAR_DIR}" \
        --query-id "${QUERY_ID}"; then
        echo "[INFO] ${YEAR} récupérée avec succès → ${YEAR_DIR}"
        N_OK=$((N_OK + 1))
    else
        echo "[ERROR] Échec pour ${YEAR} (queryId=${QUERY_ID}) -- voir le message ci-dessus." >&2
        N_FAILED=$((N_FAILED + 1))
    fi
    echo
done

echo "=== Résumé : ${N_OK} récupérée(s), ${N_SKIPPED} déjà présente(s) (sautée(s)), ${N_FAILED} échec(s) ==="
if [ "$N_FAILED" -gt 0 ]; then
    exit 1
fi
