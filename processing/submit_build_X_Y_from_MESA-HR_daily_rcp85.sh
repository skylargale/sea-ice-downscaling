#!/bin/bash
# ==============================================================
# PBS batch submission script for build_X_Y_from_MESA-HR_daily_rcp85.py on Casper.
#
# Builds the RCP8.5 daily MESA-HR (d651009) X/Y pair, 6 members, 2006-2025:
# X_MESA_HR_RCP85_daily_{interp,avg}.nc / Y_MESA_HR_RCP85_daily.nc in
# $DATA_ROOT/downscaling/training_data/mesa_rcp85_2006-2025/. Reuses the regridder
# weights written by the historical build, so run submit_build_X_Y_from_MESA-HR_daily.sh first.
# CPU/memory regridding work (xESMF + pop_tools), no GPU needed.
#
# Submit from processing/:  qsub submit_build_X_Y_from_MESA-HR_daily_rcp85.sh
# ==============================================================

#PBS -N build_MESA_RCP85_daily
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=8:mem=256GB
#PBS -l walltime=12:00:00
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

python build_X_Y_from_MESA-HR_daily_rcp85.py

echo "Job finished at $(date)"
