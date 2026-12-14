#!/bin/bash
# ==============================================================
# PBS batch submission script for build_X_Y_from_MESA-HR_daily.py on Casper.
#
# Builds the daily MESA-HR (CESM-LE d651007/d651030) X/Y perfect-model pair:
# X_MESA_HR_HIST_daily_{interp,avg}.nc / Y_MESA_HR_HIST_daily.nc in
# $DATA_ROOT/downscaling/training_data/mesa_hist_1920-2005/ (step 1 of 3, see the README). Pure CPU/memory regridding
# work (xESMF + pop_tools), no GPU needed.
#
# Submit with:  qsub submit_build_X_Y_from_MESA-HR_daily.sh
# Check status: qstat -u $USER
# ==============================================================

#PBS -N build_MESA_HR_daily
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=8:mem=256GB
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o ../logs/
#PBS -m abe
#PBS -M <EMAIL>

# Submit from processing/; PBS output goes to the repo's logs/ (-o ../logs/).

set -euo pipefail

echo "Job started on $(hostname) at $(date)"
echo "PBS_JOBID: ${PBS_JOBID:-not set}"

module load conda
conda activate seaice-downscaling

cd "$PBS_O_WORKDIR"

python build_X_Y_from_MESA-HR_daily.py

echo "Job finished at $(date)"
