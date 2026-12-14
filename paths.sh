# paths.sh: the shell counterpart of paths.py. Source it, don't run it.
#
# Every shell/PBS script finds this file by walking up from the folder it was submitted from (PBS_O_WORKDIR) or,
# outside PBS, from its own folder; then sources it. Set DATA_ROOT in the environment or in paths.local at the
# repo root (KEY=VALUE lines; PBS jobs do not inherit the login environment, so paths.local is the easy way).

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ -f "$PROJECT_ROOT/paths.local" ]; then
    _keep_data_root="${DATA_ROOT:-}"
    # shellcheck disable=SC1091
    . "$PROJECT_ROOT/paths.local"
    if [ -n "$_keep_data_root" ]; then DATA_ROOT="$_keep_data_root"; fi   # the environment wins over paths.local
    unset _keep_data_root
fi
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"

DOWNSCALING_DIR="$DATA_ROOT/downscaling"
OBS_DIR="$DATA_ROOT/observations"
TRAINING_DATA_DIR="$DOWNSCALING_DIR/training_data"
RESULTS_DIR="$PROJECT_ROOT/results"

# external inputs (defaults: NCAR GLADE), same names as in paths.py
CESM_INPUTDATA="${CESM_INPUTDATA:-/glade/campaign/cesm/cesmdata/cseg/inputdata}"
JRA55_DIR="${JRA55_DIR:-$CESM_INPUTDATA/ocn/jra55/v1.5_noleap}"
SCRIP_DIR="${SCRIP_DIR:-$CESM_INPUTDATA/share/scripgrids}"
GDEX_DIR="${GDEX_DIR:-/glade/campaign/collections/gdex/data}"

export PROJECT_ROOT DATA_ROOT DOWNSCALING_DIR OBS_DIR TRAINING_DATA_DIR RESULTS_DIR CESM_INPUTDATA JRA55_DIR SCRIP_DIR GDEX_DIR
