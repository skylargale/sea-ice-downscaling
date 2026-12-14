#!/bin/bash
# usage (from the repo root): qsub -v PRODUCTS="piomas_daily cdr_v6 is2_alongtrack_full" observations/download/submit_download.sh
#PBS -N obs_download
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=1:mem=8GB
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
bash "$PROJECT_ROOT/observations/download/download_all.sh" ${PRODUCTS}
