#!/bin/bash
# Builds the 2000-2021 conservative-truth targets (processing/build_conservative_2021.py). Submit from the repo root.
#PBS -N cons2021
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=96GB
#PBS -l walltime=03:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT/processing"
python -u build_conservative_2021.py MESA FOSI && echo "CONS2021 DONE $(date)" || echo "!!!!! cons2021 failed"
