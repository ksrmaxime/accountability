#!/bin/bash
# =============================================================================
# launch_pipeline.sh — Lance le pipeline complet en une seule commande.
#
# Usage :
#   bash launch_pipeline.sh              # pipeline complet depuis le download
#   bash launch_pipeline.sh download_yearly 2000 2025   # download année par année
#   bash launch_pipeline.sh step2        # depuis step2 (fichier téléchargé par défaut)
#   bash launch_pipeline.sh step2  /path/to/downloaded.parquet
#   bash launch_pipeline.sh step3  /path/to/step2_clean.parquet
#   bash launch_pipeline.sh step4a /path/to/step3_remote_merged/results.parquet
#   bash launch_pipeline.sh step4b /path/to/step4a_remote_merged/results.parquet
#   bash launch_pipeline.sh step5  /path/to/step4b_logit_remote_merged/results.parquet
#   bash launch_pipeline.sh step6  /path/to/step5_remote_merged/results.parquet
#
# 2026-12-01 : step3 à step6 tournent désormais exclusivement sur le backend
# distant (swiss-ai/Apertus-v1.5-70B via --backend litellm, sbatch_step*_remote_test.sh) --
# plus de chemin local 8B/GPU depuis ce launcher (toujours utilisable à la
# main via sbatch_step*_array.sh si besoin, mais plus enchaîné ici).
#
# Chaque étape soumet automatiquement la suivante elle-même, à la toute fin
# de son propre script (download -> step2 -> step3_remote_test -> ...
# -> step6_remote_test), jamais via un --dependency=afterok déclaré ici :
# step2 n'est pas un job array à fusionner, et step3-step6 distants tournent
# chacun en une seule tâche séquentielle (pas d'array non plus, un point API
# unique ne tirerait aucun bénéfice réel du parallélisme SLURM -- voir
# CONCURRENCY dans chaque sbatch_step*_remote_test.sh pour le vrai levier de
# parallélisme, les requêtes HTTP concurrentes). Un seul job actif à la fois
# -- aucun superviseur.
#
# step6 (admin_response) est la dernière étape automatisée : son fichier
# (step6_remote_task0_job<ID>.parquet) est le dataset final, analysé ensuite
# dans Stata en dehors de ce pipeline.
# =============================================================================

set -euo pipefail

WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/ACCOUNTABILITY_REPO
STEP=${1:-"download"}
INPUT=${2:-""}

cd "$WORKDIR"

case "$STEP" in
  download)
    JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_download.sh")
    echo "Pipeline lancé depuis : download  (job ${JOB_ID})"
    ;;
  download_yearly)
    START_YEAR=${2:-""}
    END_YEAR=${3:-""}
    if [[ -z "$START_YEAR" || -z "$END_YEAR" ]]; then
        echo "Usage : bash launch_pipeline.sh download_yearly <ANNEE_DEBUT> <ANNEE_FIN>"
        exit 1
    fi
    JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_download_yearly.sh" "$START_YEAR" "$END_YEAR")
    echo "Pipeline lancé depuis : download annuel ${START_YEAR}-${END_YEAR}  (1er job ${JOB_ID})"
    ;;
  step2)
    if [[ -n "$INPUT" ]]; then
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step2.sh" "$INPUT")
    else
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step2.sh")
    fi
    echo "Pipeline lancé depuis : step2 (clean/classify targets)  (job ${JOB_ID})"
    ;;
  step3)
    if [[ -n "$INPUT" ]]; then
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step3_remote_test.sh" "$INPUT")
    else
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step3_remote_test.sh")
    fi
    echo "Pipeline lancé depuis : step3 (criticism detection)  (remote job ${JOB_ID})"
    ;;
  step4a)
    if [[ -n "$INPUT" ]]; then
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step4a_remote_test.sh" "$INPUT")
    else
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step4a_remote_test.sh")
    fi
    echo "Pipeline lancé depuis : step4a (source attribution)  (remote job ${JOB_ID})"
    ;;
  step4b)
    if [[ -n "$INPUT" ]]; then
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step4b_logit_remote_test.sh" "$INPUT")
    else
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step4b_logit_remote_test.sh")
    fi
    echo "Pipeline lancé depuis : step4b (source category, logit)  (remote job ${JOB_ID})"
    ;;
  step5)
    if [[ -n "$INPUT" ]]; then
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step5_remote_test.sh" "$INPUT")
    else
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step5_remote_test.sh")
    fi
    echo "Pipeline lancé depuis : step5 (content type)  (remote job ${JOB_ID})"
    ;;
  step6)
    if [[ -n "$INPUT" ]]; then
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step6_remote_test.sh" "$INPUT")
    else
        JOB_ID=$(sbatch --parsable "${WORKDIR}/sbatch_step6_remote_test.sh")
    fi
    echo "Pipeline lancé depuis : step6 (admin response)  (remote job ${JOB_ID})"
    ;;
  *)
    echo "Étape inconnue : '$STEP'"
    echo "Étapes valides : download | download_yearly | step2 | step3 | step4a | step4b | step5 | step6"
    exit 1
    ;;
esac

echo ""
echo "Suivi : squeue -u \$USER"
echo "Logs  : ls ${WORKDIR}/logs/"
