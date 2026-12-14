#!/bin/bash
# CICE ceiling: FOSI/MESACLIP 0.1 deg truth sampled at the ICESat-2 pass-cells and bins (extract_cice_at_is2.py).
# usage (from the repo root): qsub observations/processing/submit_cice_ceiling.sh
#PBS -N cice_ceiling
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=2:mem=96GB
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT/observations/processing"
python -u extract_cice_at_is2.py
