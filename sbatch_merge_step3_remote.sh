#!/bin/bash -l
#SBATCH --job-name=merge_step3_remote
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/merge_step3_remote_%j.out
#SBATCH --error=logs/merge_step3_remote_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# 2026-12-08 -- equivalent de sbatch_merge_step3.sh (pipeline GPU local) pour
# le pipeline remote/litellm : fusionne les sorties de sbatch_step3_remote_array.sh
# puis chaine vers sbatch_step4a_remote_test.sh (single-job -- step4a/4b/5/6
# ne traitent qu'un sous-ensemble filtre par keyword_answer==YES, bien plus
# petit que les 31552/600k lignes de step3 ; ils n'ont, a priori, pas besoin
# d'etre eux-memes des arrays -- a reconsiderer si la volumetrie du
# sous-ensemble filtre s'avere trop grande une fois le passage a 600k lignes
# teste en pratique).
#
# Usage (soumis automatiquement par sbatch_step3_remote_array.sh -- pas
# besoin de lancer ceci a la main en temps normal) :
#   sbatch --dependency=afterok:<ARRAY_JOB_ID> sbatch_merge_step3_remote.sh <ARRAY_JOB_ID> <MODEL_PATH>

dcsrsoft use 20241118

set -euo pipefail

module purge
module load python/3.12.1

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO
cd "$WORKDIR"
source .venv/bin/activate

mkdir -p logs

ARRAY_JOB_ID=${1:-""}
MODEL_PATH=${2:-""}
if [ -z "$ARRAY_JOB_ID" ]; then
    echo "[ERROR] Passer le ARRAY_JOB_ID (et idealement le MODEL_PATH) en argument:"
    echo "[ERROR]   sbatch sbatch_merge_step3_remote.sh <ARRAY_JOB_ID> <MODEL_PATH>"
    exit 1
fi
if [ -z "$MODEL_PATH" ]; then
    echo "[WARN] MODEL_PATH non fourni -- le chainage vers sbatch_step4a_remote_test.sh"
    echo "[WARN] utilisera son propre defaut (swiss-ai/Apertus-v1.5-70B), pas forcement"
    echo "[WARN] le modele utilise pour ce run de step3. Verifiez/relancez a la main si besoin."
fi

OUTDIR="${WORKDIR}/data/output"
OUTBASE="${OUTDIR}/step3_remote"
MERGED_PARQUET="${OUTDIR}/step3_remote_merged_job${ARRAY_JOB_ID}.parquet"
MERGED_CSV="${OUTDIR}/step3_remote_merged_job${ARRAY_JOB_ID}.csv"

echo "=== MERGE step3_remote array job ${ARRAY_JOB_ID} (model=${MODEL_PATH:-<unset>}) ==="
echo "DATE=$(date -Is)"

export OUTDIR OUTBASE ARRAY_JOB_ID MERGED_PARQUET MERGED_CSV

python3 - <<'INNER_PYEOF'
import sys
import os
import glob
import pandas as pd

outbase        = os.environ["OUTBASE"]
job_id         = os.environ["ARRAY_JOB_ID"]
merged_parquet = os.environ["MERGED_PARQUET"]
merged_csv     = os.environ["MERGED_CSV"]

pattern = f"{outbase}_task*_job{job_id}.parquet"
files = sorted(glob.glob(pattern))

if not files:
    pattern = f"{outbase}_task*_job{job_id}.csv"
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[ERROR] Aucun fichier trouve avec le pattern: {pattern}", file=sys.stderr)
        sys.exit(1)
    dfs = [pd.read_csv(f, low_memory=False) for f in files]
else:
    dfs = [pd.read_parquet(f) for f in files]

print(f"[merge] {len(files)} fichiers trouves:")
for f, df_f in zip(files, dfs):
    print(f"  {f}  ->  {len(df_f):,} lignes")

merged = pd.concat(dfs, ignore_index=True)

sort_cols = [c for c in ["article_id", "keyword"] if c in merged.columns]
if not sort_cols:
    sort_cols = [merged.columns[0]]
merged = merged.sort_values(sort_cols).reset_index(drop=True)

merged.to_parquet(merged_parquet, index=False)
merged.to_csv(merged_csv, index=False, encoding="utf-8-sig")

print(f"\n[merge] Total: {len(merged):,} lignes (une par article+keyword)")
print(f"[merge] Trie par: {sort_cols}")
print(f"[merge] -> {merged_parquet}")
print(f"[merge] -> {merged_csv}")

answer_col = "keyword_answer"
if answer_col in merged.columns:
    counts = merged[answer_col].value_counts(dropna=False)
    total = len(merged)
    print(f"\n[merge] Distribution {answer_col} ({total:,} lignes):")
    for ans, count in counts.items():
        pct = 100 * count / total
        print(f"  {ans}: {count:,} ({pct:.1f}%)")

draft_col = answer_col + "_draft"
if draft_col in merged.columns and answer_col in merged.columns:
    both = merged[draft_col].notna() & merged[answer_col].notna()
    n_both = int(both.sum())
    if n_both:
        disagree = int((merged.loc[both, draft_col] != merged.loc[both, answer_col]).sum())
        pct = 100 * disagree / n_both
        print(f"\n[merge] Pass 1/pass 2 disagreement on {answer_col}: "
              f"{disagree:,}/{n_both:,} ({pct:.1f}%)")

INNER_PYEOF

# =============================================================================
# ARCHIVE -- resultats fusionnes + sbatch utilises sous un dossier de run
# =============================================================================

RUN_DIR="${WORKDIR}/data/output/step3_remote_merged_job${ARRAY_JOB_ID}"
mkdir -p "$RUN_DIR"

cp "$MERGED_CSV"                      "${RUN_DIR}/results.csv"              || true
cp "$MERGED_PARQUET"                  "${RUN_DIR}/results.parquet"          || true
cp "src/step3_prompts.py"             "${RUN_DIR}/prompts_used.py"          || true
cp "sbatch_step3_remote_array.sh"     "${RUN_DIR}/sbatch_array_used.sh"     || true
cp "$0"                               "${RUN_DIR}/sbatch_merge_used.sh"     || true

echo "=== ARCHIVED ==="
echo "Run folder : ${RUN_DIR}"
echo "  results.csv / results.parquet  (une ligne par article+keyword)"
echo "  prompts_used.py"
echo "  sbatch_array_used.sh / sbatch_merge_used.sh"

echo "Merge termine."
echo "${RUN_DIR}" > "${WORKDIR}/data/output/.last_step3_remote_archive"

# -- Auto-chain -----------------------------------------------------------------
if [[ -n "$MODEL_PATH" ]]; then
    sbatch "${WORKDIR}/sbatch_step4a_remote_test.sh" "${MERGED_PARQUET}" "${MODEL_PATH}"
    echo "[chain] -> sbatch_step4a_remote_test.sh submitted (input: ${MERGED_PARQUET}, model: ${MODEL_PATH})"
else
    sbatch "${WORKDIR}/sbatch_step4a_remote_test.sh" "${MERGED_PARQUET}"
    echo "[chain] -> sbatch_step4a_remote_test.sh submitted (input: ${MERGED_PARQUET}, model: <default>)"
fi
