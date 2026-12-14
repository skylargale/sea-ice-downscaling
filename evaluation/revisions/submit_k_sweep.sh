#!/bin/bash
# Scores the K-sweep re-inference (k_sweep.py). Submit from the repo root with -W depend=afterok:<KSWEEP jobs>.
#PBS -N k_sweep
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=300GB
#PBS -l walltime=06:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT"
python -u evaluation/revisions/k_sweep.py && echo "K SWEEP DONE $(date)" || echo "!!!!! k_sweep failed"
