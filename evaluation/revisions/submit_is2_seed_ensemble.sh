#!/bin/bash
# Scores EngressNet vs the seed ensemble on the ICESat-2 testbed (is2_seed_ensemble.py). Submit from the repo root with
# -W depend=afterok:<seedens_cells job> (observations/inference/submit_seedens_obs_inference.py).
#PBS -N is2_seedens
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=2:mem=40GB
#PBS -l walltime=00:30:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT"
python -u evaluation/revisions/is2_seed_ensemble.py && echo "IS2 SEEDENS DONE $(date)" || echo "!!!!! is2_seed_ensemble failed"
