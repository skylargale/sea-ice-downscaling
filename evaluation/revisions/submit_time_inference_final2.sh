#!/bin/bash
#PBS -N final2_time
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:ngpus=1:mem=64GB:gpu_type=v100
#PBS -l walltime=00:30:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
export PYTHONPATH="$PROJECT_ROOT/evaluation:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"
python -u evaluation/revisions/time_inference_final2.py
