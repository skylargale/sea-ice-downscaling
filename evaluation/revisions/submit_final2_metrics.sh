#!/bin/bash
# Revised final model (FINAL_SET=final2): D metrics (+ 10-model seed ensemble), IIEE check, Fig. 10 community values.
#PBS -N final2_metrics
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=150GB
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT"
export FINAL_SET=final2 NCPUS=4
for ds in MESA FOSI; do
  python -u evaluation/revisions/spatial_prob_metrics.py --dataset $ds --window 2000-2020 --seedwin FINAL2_${ds}_detmse_random1825,FINAL2_${ds}_detmse_seedens || echo "!!!!! D $ds failed"
done
python -u evaluation/revisions/iiee_check.py || echo "!!!!! iiee failed"
python -u evaluation/revisions/community_table4.py || echo "!!!!! table4 failed"
echo "METRICS DONE $(date)"
