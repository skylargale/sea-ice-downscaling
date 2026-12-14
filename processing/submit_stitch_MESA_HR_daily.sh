#!/bin/bash
# ==============================================================
# PBS batch submission script for stitch_MESA_HR_daily_hist_rcp85.py on Casper.
#
# Run after the historical (submit_build_X_Y_from_MESA-HR_daily.sh) and RCP8.5
# (submit_build_X_Y_from_MESA-HR_daily_rcp85.sh) builds. Joins them (6 members,
# time >= 1999-01-01) into X_MESA_HR_daily_{interp,avg}.nc / Y_MESA_HR_daily.nc in
# $DATA_ROOT/downscaling/training_data/, the files submit_engressnet_daily_mesa.sh reads.
#
# Submit from processing/:  qsub submit_stitch_MESA_HR_daily.sh
# ==============================================================

#PBS -N stitch_MESA_HR_daily
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=256GB
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o ../logs/
#PBS -m abe
#PBS -M <EMAIL>

set -euo pipefail

echo "Job started on $(hostname) at $(date)"
echo "PBS_JOBID: ${PBS_JOBID:-not set}"

module load conda
conda activate seaice-downscaling

cd "$PBS_O_WORKDIR"

python stitch_MESA_HR_daily_hist_rcp85.py

echo "Job finished at $(date)"
