#!/bin/bash
# Makes every figures/figures_v2 figure: builds the figure data (build_figure_data.py), then runs make_v2_figures.py top to bottom on a compute node (the map figures need
# ~64 GB). The model is FINAL_SET in the Setup cell of that file (final2 = paper figures, written to figures/figures_v2/).
# Submit from the repo root:  qsub figures/figures_v2/submit_make_v2_figures.sh
#PBS -N make_v2_figs
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=200GB
#PBS -l walltime=03:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
cd "$PROJECT_ROOT/figures/figures_v2"
python -u build_figure_data.py && (cd ../.. && python -u evaluation/revisions/sit_type_metrics.py && python -u evaluation/revisions/psd_dates.py) && python -u make_v2_figures.py && echo "FIGURES DONE $(date)" || echo "!!!!! figures failed"
