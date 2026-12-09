#!/bin/bash -l
#SBATCH --job-name=merge_step4b_logit_remote
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/merge_step4b_logit_remote_%j.out
#SBATCH --error=logs/merge_step4b_logit_remote_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# 2026-12-09 -- equivalent of the classic pipeline's sbatch_merge_step4b_logit.sh
# for the remote/litellm array chain (same mechanism as sbatch_merge_step3_remote.sh
# -- see that file and sbatch_step3_remote_array.sh for the full rationale).
# step4b -- run on every source_attribution == "SOURCED" row.
#
# Usage (submitted automatically by sbatch_step4b_logit_remote_array.sh -- no need to run by hand):
#   sbatch --dependency=afterok:<ARRAY_JOB_ID> sbatch_merge_step4b_logit_remote.sh <ARRAY_JOB_ID> <MODEL_PATH>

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
    echo "[ERROR]   sbatch sbatch_merge_step4b_logit_remote.sh <ARRAY_JOB_ID> <MODEL_PATH>"
    exit 1
fi
if [ -z "$MODEL_PATH" ]; then
    echo "[WARN] MODEL_PATH non fourni -- le chainage vers sbatch_step5_remote_array.sh"
    echo "[WARN] utilisera son propre defaut, pas forcement le modele utilise pour ce"
    echo "[WARN] run. Verifiez/relancez a la main si besoin."
fi

OUTDIR="${WORKDIR}/data/output"
OUTBASE="${OUTDIR}/step4b_logit_remote"
MERGED_PARQUET="${OUTDIR}/step4b_logit_remote_merged_job${ARRAY_JOB_ID}.parquet"
MERGED_CSV="${OUTDIR}/step4b_logit_remote_merged_job${ARRAY_JOB_ID}.csv"

echo "=== MERGE step4b_logit_remote array job ${ARRAY_JOB_ID} (model=${MODEL_PATH:-<unset>}) ==="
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

print(f"\n[merge] Total: {len(merged):,} lignes")
print(f"[merge] Trie par: {sort_cols}")
print(f"[merge] -> {merged_parquet}")
print(f"[merge] -> {merged_csv}")

answer_col = "source_category"
if answer_col in merged.columns:
    counts = merged[answer_col].value_counts(dropna=False)
    total = len(merged)
    print(f"\n[merge] Distribution {answer_col} ({total:,} lignes):")
    for ans, count in counts.items():
        pct = 100 * count / total
        print(f"  {ans}: {count:,} ({pct:.1f}%)")

INNER_PYEOF

# =============================================================================
# ARCHIVE -- resultats fusionnes + sbatch utilises sous un dossier de run
# =============================================================================

RUN_DIR="${WORKDIR}/data/output/step4b_logit_remote_merged_job${ARRAY_JOB_ID}"
mkdir -p "$RUN_DIR"

cp "$MERGED_CSV"                   "${RUN_DIR}/results.csv"          || true
cp "$MERGED_PARQUET"               "${RUN_DIR}/results.parquet"      || true
cp "src/step4b_logit_prompts_remote.py"                "${RUN_DIR}/prompts_used.py"      || true
cp "sbatch_step4b_logit_remote_array.sh"                "${RUN_DIR}/sbatch_array_used.sh" || true
cp "$0"                            "${RUN_DIR}/sbatch_merge_used.sh" || true

echo "=== ARCHIVED ==="
echo "Run folder : ${RUN_DIR}"

echo "Merge termine."
echo "${RUN_DIR}" > "${WORKDIR}/data/output/.last_step4b_logit_remote_archive"

# -- Auto-chain -----------------------------------------------------------------
if [[ -n "$MODEL_PATH" ]]; then
    sbatch "${WORKDIR}/sbatch_step5_remote_array.sh" "${MERGED_PARQUET}" "${MODEL_PATH}"
    echo "[chain] -> sbatch_step5_remote_array.sh submitted (input: ${MERGED_PARQUET}, model: ${MODEL_PATH})"
else
    sbatch "${WORKDIR}/sbatch_step5_remote_array.sh" "${MERGED_PARQUET}"
    echo "[chain] -> sbatch_step5_remote_array.sh submitted (input: ${MERGED_PARQUET}, model: <default>)"
fi
