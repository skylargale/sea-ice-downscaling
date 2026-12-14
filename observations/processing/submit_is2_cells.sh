#!/bin/bash
# ICESat-2 pass-cells: bin the full-resolution IS2SITDAT4 granules into 0.1 deg pass-cells and 10 km bins (4 parallel workers,
# resumable per-granule cache), then merge into pass_cells.parquet / bins10km.parquet (build_is2_cells.py).
# Download first: qsub -v PRODUCTS="is2_alongtrack_full cdr_v6" observations/download/submit_download.sh
# Needs results/FINAL2_FOSI_random1825 (land mask) and the CDR v6 file (convert_cdr_v6_to_noleap.py).
# usage (from the repo root): qsub observations/processing/submit_is2_cells.sh
#PBS -N is2_cells
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=8:mem=96GB
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o logs/
set -euo pipefail
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT/observations/processing"
echo "start $(date) on $(hostname)"
for w in 0 1 2 3; do python -u build_is2_cells.py granules $w 4 & done
wait
python -u build_is2_cells.py merge
echo "end $(date)"
