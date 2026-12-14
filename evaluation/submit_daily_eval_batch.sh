#!/bin/bash
# ==============================================================
# PBS batch submission script for run_daily_eval_batch.py on Casper: every per-run figure and table of one batch.
#
# CPU-only (no training, just loading eval_data/fields.npz and regenerating figures/tables),
# so unlike submit_engressnet*.sh this requests no GPU. Memory sized generously: the MESA
# daily-combo batches' fields.npz run up to ~4.4GB compressed, and preds_all_phys (the
# K_eval-member ensemble) decompresses much larger than that in memory -- single-run peaks of
# 15-25GB were observed interactively, so 128GB leaves ample headroom across a whole batch's
# runs processed serially (each run's arrays are freed before the next one loads).
#
# Submit with:  qsub -v BATCH_DIR="results/FINAL2_FOSI_random1825" evaluation/submit_daily_eval_batch.sh   (from the repo root)
# Check status: qstat -u $USER
# (normally invoked via submit_daily_eval_sweep.sh, which loops over every batch directory)
# ==============================================================

#PBS -N daily_eval
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=128GB
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o logs/
#PBS -m abe
#PBS -M <EMAIL>
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }

set -euo pipefail

BATCH_DIR="${BATCH_DIR:?Must set BATCH_DIR, e.g. -v BATCH_DIR=results/FINAL2_FOSI_random1825}"

module load conda
conda activate seaice-downscaling

# Run from the repo root: --save-root defaults to the relative path "evaluation/saved_figs".
cd "$PROJECT_ROOT"

echo "Batch dir: $BATCH_DIR"
echo "Job started at $(date)"

python evaluation/run_daily_eval_batch.py --batch-dir "$BATCH_DIR"

echo "Job finished at $(date)"
