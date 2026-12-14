#!/bin/bash
# ==============================================================
# PIOMAS application inputs for 2010-2023, one year at a time, with CDR v6 concentration:
#   1. processing/build_X_Y_PIOMAS_obs_2021_daily.py             -> X_PIOMAS_obs_<y>_cdrv6_daily_interp.nc, Y_PIOMAS_obs_<y>_cdrv6_daily.nc
#   2. processing/build_X_Y_PIOMAS_obs_2021_daily_v2_landfixed.py -> X/Y_PIOMAS_obs_<y>_cdrv6_daily_v2*.nc  (Y used as truth)
#   3. processing/build_X_PIOMAS_obs_2021_daily_v3_avg.py (PIOMAS_COAST_FILL=1) -> X_PIOMAS_obs_<y>_cdrv6_daily_v4_avg_coastfill.nc
# then concat_piomas_years.py joins 2017-2022 for the ICESat-2 testbed.
# Years run sequentially: step 3 rewrites a shared weights file.
# Needs: PIOMAS daily (processing/convert_PIOMAS_hiday_raw.py) and the CDR v6 file (observations/processing/convert_cdr_v6_to_noleap.py).
# usage (from the repo root): qsub [-v YEARS="2018 2019"] observations/inference/submit_build_X_Y_PIOMAS_obs_2010-2023.sh
# ==============================================================
#PBS -N build_PIOMAS_1023
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=8:mem=128GB
#PBS -l walltime=08:00:00
#PBS -j oe
#PBS -o logs/
set -euo pipefail
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT/processing"
export FILE_TAG=_cdrv6
export CDR_PATH="$OBS_DIR/sea-ice-concentration/CDR_v6_daily/cdr_seaice_conc_daily_nh.v6.noleap.20100101-20231231.nc"
export CDR_START=2010-01-01 CDR_END=2023-12-31
for year in ${YEARS:-$(seq 2010 2023)}; do
    echo "=================== ${year}  $(date) ==================="
    export PIOMAS_YEAR=$year
    python build_X_Y_PIOMAS_obs_2021_daily.py
    python build_X_Y_PIOMAS_obs_2021_daily_v2_landfixed.py
    PIOMAS_COAST_FILL=1 python build_X_PIOMAS_obs_2021_daily_v3_avg.py
done
python "$PROJECT_ROOT/observations/inference/concat_piomas_years.py" --years 2017-2022
echo "Job finished at $(date)"
