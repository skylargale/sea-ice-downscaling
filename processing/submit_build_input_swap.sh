#!/bin/bash
# usage (from the repo root): qsub -v STEPS="topaz4ml c2s_smos petty_gpsat" processing/submit_build_input_swap.sh
#PBS -N build_swap
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=96GB
#PBS -l walltime=08:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
set -euo pipefail
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT/processing"
python build_input_swap.py ${STEPS}
