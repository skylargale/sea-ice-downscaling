#!/bin/bash
# ==============================================================
# Downloads the observational data the PIOMAS / ICESat-2 testbed needs into $DATA_ROOT/observations/<product>/.
# wget -c everywhere, so re-running resumes.
#
# usage: bash download_all.sh <product> [<product> ...]
#   piomas_daily         PIOMAS v2.1 daily thickness (hiday), 2009-2024 -> PIOMAS_daily/  (processing/convert_PIOMAS_hiday_raw.py)
#   cdr_v6               NOAA/NSIDC CDR G02202 v6 daily NH concentration, 2010-2023 -> sea-ice-concentration/CDR_v6_daily/
#                        (observations/processing/convert_cdr_v6_to_noleap.py)
#   is2_alongtrack_full  ICESat-2 IS2SITDAT4 v1 full-resolution along-track thickness (~200 GB, 13,521 granules)
#                        -> ICESat2_IS2SITDAT4_full/  (observations/processing/build_is2_cells.py)
# Submit as a PBS job with submit_download.sh.
#
# ICESat-2 files need a NASA Earthdata login: put "machine urs.earthdata.nasa.gov login <user> password <password>" in
# ~/.netrc (chmod 600). No credentials are stored in this repository.
# ==============================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_r="${PROJECT_ROOT:-$HERE}"; while [ "$_r" != / ] && [ ! -f "$_r/paths.sh" ]; do _r="$(dirname "$_r")"; done
source "$_r/paths.sh" || { echo "paths.sh not found" >&2; exit 1; }
RAW="$OBS_DIR"
EDL="--load-cookies $HOME/.urs_cookies --save-cookies $HOME/.urs_cookies --keep-session-cookies --auth-no-challenge"

piomas_daily() {
    mkdir -p "$RAW/PIOMAS_daily" && cd "$RAW/PIOMAS_daily"
    for y in $(seq 2009 2024); do
        [ -f hiday.H$y ] && continue
        wget -nv -c https://pscfiles.apl.uw.edu/zhang/PIOMAS/data/v2.1/hiday/hiday.H$y.gz && gunzip -kf hiday.H$y.gz
    done
}
cdr_v6() {
    mkdir -p "$RAW/sea-ice-concentration/CDR_v6_daily" && cd "$RAW/sea-ice-concentration/CDR_v6_daily"
    for y in $(seq 2010 2023); do
        wget -nv -c https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/aggregate/sic_psn25_${y}0101-${y}1231_v06r00.nc
    done
}
is2_alongtrack_full() {
    mkdir -p "$RAW/ICESat2_IS2SITDAT4_full" && cd "$RAW/ICESat2_IS2SITDAT4_full"
    xargs -P 6 -n 100 wget -nv -c $EDL < "$HERE/is2sitdat4_full_urls.txt"   # 6 parallel streams
}

for p in "$@"; do
    echo "===== $p  $(date) ====="
    $p || echo "!!!!! $p exited with an error"
done
echo "done $(date)"
