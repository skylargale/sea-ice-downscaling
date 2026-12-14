#!/bin/bash
# Final round: after the sensitivity runs (training/submit_sensitivity_final2.sh) finish, restore the original truth in every
# SENS2 batch (evaluation/restore_raw_truth.py) and score all runs (sensitivity_final2_metrics.py, headline convention).
# Submit from the repo root (optionally with -W depend=afterany:<jobids>).
#PBS -N sens2_eval
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=200GB
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT"
export PYTHONPATH="$PWD/evaluation:${PYTHONPATH:-}"
python -u evaluation/restore_raw_truth.py results/SENS2_* || echo "!!!!! restore failed"
python -u evaluation/revisions/sensitivity_final2_metrics.py ${DATASETS:-FOSI MESA} || echo "!!!!! scoring failed"
echo "SENS2 EVAL DONE $(date)"
