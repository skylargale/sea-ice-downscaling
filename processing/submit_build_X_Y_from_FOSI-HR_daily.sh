#!/bin/bash
# ==============================================================
# PBS batch submission script for build_X_Y_from_FOSI-HR_daily.py on Casper.
#
# Builds the daily FOSI_BGC HR (JRA55-forced t13) X/Y perfect-model pair:
# X_FOSI_HR_JRA55_daily_{interp,avg}.nc / Y_FOSI_HR_JRA55_daily.nc in
# $DOWNSCALING_DIR. Deliberately a distinct
# run_name/filename from the existing monthly X_FOSI_HR_JRA55_*.nc /
# Y_FOSI_HR_JRA55.nc, which functions_engressnet.py's DEFAULT_X_PATH/
# DEFAULT_Y_PATH currently point at -- this job does NOT overwrite that live
# training data; swap the default paths yourself once you want to train on
# the daily version. Pure CPU/memory regridding work (xESMF), no GPU needed.
#
# Submit with:  qsub submit_build_X_Y_from_FOSI-HR_daily.sh
# Check status: qstat -u $USER
# ==============================================================

#PBS -N build_FOSI_HR_daily
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=8:mem=128GB
#PBS -l walltime=06:00:00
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

python build_X_Y_from_FOSI-HR_daily.py

echo "Job finished at $(date)"
