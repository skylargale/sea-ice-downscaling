#!/bin/bash
# Final round (2026-11-16): trim the final model's PIOMAS 2018-2022 output to the ICESat-2 period (trim_piomas_to_is2_window.py),
# then re-sample the ICESat-2 pass-cells/bins from the trimmed output under a check name and confirm they equal the cell files
# Table 3 / Figs. 9c and 12 / is2_spread_error.py use (final2_piomas, final2_detmse_piomas). Submit from the repo root.
#PBS -N trim_piomas
#PBS -A <PROJECT_CODE>
#PBS -q casper
#PBS -l select=1:ncpus=4:mem=64GB
#PBS -l walltime=03:00:00
#PBS -j oe
#PBS -o logs/
# Repo paths (DATA_ROOT etc.): paths.sh at the repo root, found by walking up from the submit folder; see README.
_r="${PROJECT_ROOT:-${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found: submit from inside the repo" >&2; exit 1; }
module load conda
conda activate seaice-downscaling
V6="$PROJECT_ROOT"
IS2E="$OBS_DIR/ICESat2_IS2SITDAT4_cells/eval"
cd $V6 && python -u evaluation/revisions/trim_piomas_to_is2_window.py || exit 1
cd $V6/observations/processing
python -u extract_alongtrack_ensemble.py cells PIOMAS_2018-2022_FINAL2_FOSI trimcheck_final2_piomas || exit 1
python -u extract_alongtrack_ensemble.py cells PIOMAS_2018-2022_FINAL2_FOSI_detmse trimcheck_final2_detmse_piomas || exit 1
python - <<EOF
import numpy as np
ok = True
for old, new in (("final2_piomas", "trimcheck_final2_piomas"), ("final2_detmse_piomas", "trimcheck_final2_detmse_piomas")):
    for kind in ("cells", "bins"):
        a, b = np.load(f"$IS2E/{old}_{kind}.npz"), np.load(f"$IS2E/{new}_{kind}.npz")
        for k in ("members", "ensmean", "bilinear", "truth"):
            same = np.array_equal(a[k], b[k], equal_nan=True)
            ok &= same
            print(old, kind, k, "identical" if same else "!!!!! DIFFERENT")
print("TRIM CHECK", "PASSED: Table 3 inputs identical" if ok else "FAILED")
EOF
rm -f $IS2E/trimcheck_*.npz
echo "TRIM DONE $(date)"
