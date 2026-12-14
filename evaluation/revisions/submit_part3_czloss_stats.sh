#!/bin/bash
# Final round part 3, item 5: restore the raw truth of the coarse-zero-in-loss run (results/P3_FOSI_czloss) and score it with
# part3_perfect_model_stats.py next to the final model. Submit from the repo root with -W depend=afterok:<training job>.
#PBS -N p3_czstats
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=64GB
#PBS -l walltime=01:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT"
python -u evaluation/restore_raw_truth.py results/P3_FOSI_czloss || echo "!!!!! restore failed"
RUN=$(ls -d results/P3_FOSI_czloss/*/ | head -1)
python -u evaluation/revisions/part3_perfect_model_stats.py \
    "FOSI final (zero rule at inference only)=results/FINAL2_FOSI_random1825/F2eng_F_2000-2020_2021_6666801.casper-pbs" \
    "FOSI zero rule in the loss too=${RUN%/}" > results/revisions_2026-11/part3_czloss_stats.txt 2>&1 || echo "!!!!! stats failed"
cat results/revisions_2026-11/part3_czloss_stats.txt
echo "P3 CZ STATS DONE $(date)"
