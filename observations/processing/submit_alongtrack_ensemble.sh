#!/bin/bash
# Sample PIOMAS-applied ensembles at the ICESat-2 pass-cells and 10 km bins (extract_alongtrack_ensemble.py cells).
# STEPS is a space-separated list of cells:<BATCH>:<NAME>; observations/inference/submit_final2_obs_inference.py and
# submit_seedens_obs_inference.py submit this script with the right STEPS after their inference jobs.
# usage (from the repo root): qsub -v STEPS="cells:PIOMAS_2018-2022_FINAL2_FOSI:final2_piomas" observations/processing/submit_alongtrack_ensemble.sh
#PBS -N at_ens
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=2:mem=64GB
#PBS -l walltime=06:00:00
#PBS -j oe
#PBS -o logs/
set -euo pipefail
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT/observations/processing"
: "${STEPS:?set STEPS=\"cells:<BATCH>:<NAME> ...\" with qsub -v}"
for s in $STEPS; do
    IFS=: read -r what b n <<< "$s"
    echo "===== $what $b $n $(date)"
    python -u extract_alongtrack_ensemble.py "$what" "$b" "$n"
done
