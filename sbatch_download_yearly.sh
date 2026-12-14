#!/bin/bash -l
#SBATCH --job-name=download_year
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/download_year_%j.out
#SBATCH --error=logs/download_year_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=FAIL

# ═══════════════════════════════════════════════════════════════════════════
# Download Swissdox UNE ANNÉE À LA FOIS, enchaîné automatiquement
#
#   Lancement (une seule commande pour toute la période) :
#       sbatch sbatch_download_yearly.sh 2000 2025
#
#   Chaque job télécharge UNE année, puis soumet lui-même le job de l'année
#   suivante. Les requêtes Swissdox sont donc strictement consécutives (jamais
#   deux en parallèle). Après la dernière année, le job de regroupement
#   (sbatch_download_merge_years.sh) est soumis automatiquement ; il soumet
#   ensuite sbatch_step2.sh.
#
#   Tout est rangé dans : data/input/download_years_chain<ID du 1er job>/
#       year_2000/  year_2001/  ...  (un sous-dossier par année)
#
#   Reprise après un échec (ex. l'année 2007 a échoué) : relancer à partir de
#   cette année en donnant le dossier de la chaîne ; les années déjà
#   téléchargées sont sautées :
#       sbatch sbatch_download_yearly.sh 2007 2025 <dossier de la chaîne>
#
#   2026-12-12 : si l'échec a eu lieu APRÈS la soumission de la requête Swissdox
#   (le .out de l'année en question affiche une ligne "[Swissdox] queryId=...")
#   la requête a continué de tourner côté serveur malgré le crash du job.
#   Un 4e argument optionnel reprend cette requête déjà soumise au lieu d'en
#   relancer une nouvelle (qui refait tourner l'API ~plusieurs heures pour rien) :
#       sbatch sbatch_download_yearly.sh 2020 2025 <dossier de la chaîne> <QUERY_ID>
#   Ce QUERY_ID ne vaut que pour l'année relancée ; les années suivantes de la
#   chaîne soumettent chacune leur propre requête normalement.
#
#   2026-12-14 : un 5e argument optionnel NO_AUTO_MERGE="1" empêche le
#   déclenchement automatique de sbatch_download_merge_years.sh (et donc de
#   toute la suite step2->step7) une fois la dernière année téléchargée -- la
#   chaîne télécharge jusqu'au bout puis s'arrête, pour que le regroupement et
#   la suite soient lancés manuellement plus tard (ex. attendre qu'un autre
#   lot, comme 2000-2018, ait fini sa propre passe step2->step7 avant de
#   lancer celle de 2019-2025). Contrairement à QUERY_ID (4e argument,
#   spécifique à une année), ce 5e argument SE PROPAGE à chaque année de la
#   chaîne (le 4e argument transmis à l'année suivante est remis à vide) :
#       sbatch sbatch_download_yearly.sh 2021 2025 <dossier de la chaîne> "" 1
#   Une fois prêt, lancer le regroupement+suite manuellement :
#       sbatch sbatch_download_merge_years.sh <dossier de la chaîne> ...
# ═══════════════════════════════════════════════════════════════════════════

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

set -eo pipefail

# Logs écrits immédiatement dans le .out (sinon Python les garde en mémoire)
export PYTHONUNBUFFERED=1

REPO_DIR="/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO"
cd "${REPO_DIR}"
mkdir -p logs

module purge
dcsrsoft use 20241118
module load python/3.12.1

set -u
source .venv/bin/activate

# ── Arguments ──────────────────────────────────────────────────────────────
YEAR="${1:-}"
END_YEAR="${2:-}"
CHAIN_DIR="${3:-}"
QUERY_ID="${4:-}"   # 2026-12-12: reprise d'une requête Swissdox déjà soumise (voir en-tête)
NO_AUTO_MERGE="${5:-}"   # 2026-12-14: "1" = ne pas enchaîner sur le regroupement/step2 (voir en-tête)
if ! [[ "$YEAR" =~ ^[0-9]{4}$ && "$END_YEAR" =~ ^[0-9]{4}$ ]] || [ "$YEAR" -gt "$END_YEAR" ]; then
    echo "[ERROR] Usage: sbatch sbatch_download_yearly.sh <ANNEE_DEBUT> <ANNEE_FIN> [DOSSIER_CHAINE] [QUERY_ID] [NO_AUTO_MERGE]"
    exit 1
fi
if [ -z "$CHAIN_DIR" ]; then
    # 1er job de la chaîne : crée le dossier et note la période complète
    CHAIN_DIR="${REPO_DIR}/data/input/download_years_chain${SLURM_JOB_ID}"
    mkdir -p "$CHAIN_DIR"
    printf "start_year=%s\nend_year=%s\n" "$YEAR" "$END_YEAR" > "$CHAIN_DIR/chain_info.txt"
fi
mkdir -p "$CHAIN_DIR"
YEAR_DIR="${CHAIN_DIR}/year_${YEAR}"

echo "=== Download annuel : ${YEAR} (chaîne jusqu'à ${END_YEAR}) ==="
echo "JOBID=${SLURM_JOB_ID:-<unset>} HOST=$(hostname) DATE=$(date -Is)"
echo "CHAIN_DIR=${CHAIN_DIR}"

export TMPDIR="/scratch/mkaiser3/tmp_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"

# ── Téléchargement de l'année (sauté si déjà fait) ──────────────────────────
QUERY_ID_ARGS=()
if [ -n "$QUERY_ID" ]; then
    echo "[INFO] Reprise de la requête Swissdox existante pour ${YEAR}: ${QUERY_ID}"
    QUERY_ID_ARGS=(--query-id "$QUERY_ID")
fi
if [ -f "${YEAR_DIR}/swissdox_articles_lead.parquet" ]; then
    echo "[INFO] ${YEAR} déjà téléchargée, on passe."
else
    mkdir -p "$YEAR_DIR"
    python scripts/download.py \
      --start "${YEAR}-01-01" \
      --end "${YEAR}-12-31" \
      --max-results 1000000 \
      --max-wait-hours 22 \
      --outdir "${YEAR_DIR}" \
      ${QUERY_ID_ARGS[@]+"${QUERY_ID_ARGS[@]}"}
    echo "[INFO] ${YEAR} terminée → ${YEAR_DIR}"
fi

# ── Enchaînement ────────────────────────────────────────────────────────────
# (on n'arrive ici que si l'année a réussi : set -e arrête le script sinon)
if [ "$YEAR" -lt "$END_YEAR" ]; then
    NEXT=$((YEAR + 1))
    echo "[INFO] Soumission de l'année ${NEXT}…"
    # QUERY_ID (4e arg) remis à vide : c'est specifique a CETTE annee, ne doit
    # jamais etre reutilise pour l'annee suivante. NO_AUTO_MERGE (5e arg) est
    # propage tel quel pour que le "ne pas enchainer" tienne jusqu'au bout.
    sbatch "${REPO_DIR}/sbatch_download_yearly.sh" "$NEXT" "$END_YEAR" "$CHAIN_DIR" "" "$NO_AUTO_MERGE"
elif [ "$NO_AUTO_MERGE" = "1" ]; then
    echo "[INFO] Dernière année faite (${YEAR}). NO_AUTO_MERGE=1 -- pas d'enchaînement automatique."
    echo "[INFO] Quand tu seras prêt, lance manuellement :"
    echo "[INFO]   sbatch ${REPO_DIR}/sbatch_download_merge_years.sh ${CHAIN_DIR} ..."
else
    echo "[INFO] Dernière année faite. Soumission du regroupement…"
    sbatch "${REPO_DIR}/sbatch_download_merge_years.sh" "$CHAIN_DIR"
fi
