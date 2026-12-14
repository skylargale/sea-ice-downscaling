#!/bin/bash
# Recompute ocean-only spread-skill ratio / CRPS / deterministic MAE from saved fields.npz.
# Submit from the repo root: qsub -v BATCH_DIRS="results/A results/B" evaluation/submit_recompute_ocean_metrics.sh
#PBS -N recompute_ocean
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=2:mem=96GB
#PBS -l walltime=03:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }

set -euo pipefail
BATCH_DIRS="${BATCH_DIRS:?Must set BATCH_DIRS}"
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT"
python -u evaluation/recompute_ocean_metrics.py --out-dir evaluation/corrected_calibration $BATCH_DIRS
