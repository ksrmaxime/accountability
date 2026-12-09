#!/bin/bash -l
#SBATCH --job-name=merge_step7_remote
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/merge_step7_remote_%j.out
#SBATCH --error=logs/merge_step7_remote_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# 2026-12-09 -- same array-merge mechanism as sbatch_merge_step3_remote.sh,
# for step7 (response strategy typology). This is the LAST stage of the
# chained remote pipeline -- no further auto-chain after this one (step 7
# runs only on admin_response == "YES" rows, the smallest population in the
# whole pipeline).
#
# Usage (submitted automatically by sbatch_step7_remote_array.sh -- no need
# to run by hand):
#   sbatch --dependency=afterok:<ARRAY_JOB_ID> sbatch_merge_step7_remote.sh <ARRAY_JOB_ID> <MODEL_PATH>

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
    echo "[ERROR] Passer le ARRAY_JOB_ID en argument:"
    echo "[ERROR]   sbatch sbatch_merge_step7_remote.sh <ARRAY_JOB_ID> <MODEL_PATH>"
    exit 1
fi

OUTDIR="${WORKDIR}/data/output"
OUTBASE="${OUTDIR}/step7_remote"
MERGED_PARQUET="${OUTDIR}/step7_remote_merged_job${ARRAY_JOB_ID}.parquet"
MERGED_CSV="${OUTDIR}/step7_remote_merged_job${ARRAY_JOB_ID}.csv"

echo "=== MERGE step7_remote array job ${ARRAY_JOB_ID} (model=${MODEL_PATH:-<unset>}) ==="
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

# step7 is multi-label (9 CATEGORIES columns), not a single answer_col --
# same per-category YES-count summary as scripts/step7_response_strategy.py's
# own end-of-run print, rather than the generic single-column distribution
# every other merge script prints.
sys.path.insert(0, ".")
try:
    from src.step7_prompts_remote import CATEGORIES
    labels_col = "response_strategy_labels"
    if labels_col in merged.columns:
        na_count = int(merged[labels_col].isna().sum())
        none_count = int((merged[labels_col] == "None").sum())
        classified = int(merged[labels_col].notna().sum()) - none_count
        print(f"\n[merge] {classified:,} classified with >=1 strategy, "
              f"{none_count:,} classified as 'None', {na_count:,} NA/untouched")
        for cat in CATEGORIES:
            col = f"response_strategy_{cat.lower()}"
            if col in merged.columns:
                yes_count = int((merged[col] == "YES").sum())
                print(f"  {cat}: {yes_count:,} YES")
except Exception as exc:
    print(f"[merge] WARNING: could not print step7 category summary: {exc!r}")

INNER_PYEOF

# =============================================================================
# ARCHIVE -- resultats fusionnes + sbatch utilises sous un dossier de run
# =============================================================================

RUN_DIR="${WORKDIR}/data/output/step7_remote_merged_job${ARRAY_JOB_ID}"
mkdir -p "$RUN_DIR"

cp "$MERGED_CSV"                        "${RUN_DIR}/results.csv"          || true
cp "$MERGED_PARQUET"                    "${RUN_DIR}/results.parquet"      || true
cp "src/step7_prompts_remote.py"        "${RUN_DIR}/prompts_used.py"      || true
cp "sbatch_step7_remote_array.sh"       "${RUN_DIR}/sbatch_array_used.sh" || true
cp "$0"                                 "${RUN_DIR}/sbatch_merge_used.sh" || true

echo "=== ARCHIVED ==="
echo "Run folder : ${RUN_DIR}"

echo "Merge termine."
echo "${RUN_DIR}" > "${WORKDIR}/data/output/.last_step7_remote_archive"

echo ""
echo "[pipeline] step7 (response strategy) is the last automated stage of the"
echo "[pipeline] remote/litellm chain."
echo "[pipeline] Final dataset for analysis: ${MERGED_PARQUET}"
echo "[pipeline] Further analysis is done externally in Stata -- nothing more to chain."
