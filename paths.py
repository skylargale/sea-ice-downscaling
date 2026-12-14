"""
paths.py: every file-system location the Python code uses, in one place.

Set one variable, DATA_ROOT, before running anything:

    export DATA_ROOT=/path/to/data          # or put "DATA_ROOT=/path/to/data" in paths.local at the repo root

DATA_ROOT holds two folders:
    downscaling/    training pairs, application inputs, ancillary maps, intermediate outputs
    observations/   raw observational products (PIOMAS daily, ICESat-2 pass-cells)

PROJECT_ROOT is the folder this file is in (the repo checkout); results/, weighted_grids/ and logs/ are created there.
It can be overridden with the PROJECT_ROOT environment variable.

The raw model and reanalysis inputs (CESM inputdata, NCAR GDEX MESACLIP, FOSI_BGC, PIOMAS grid, NSIDC CDR) default to
their locations on NCAR's GLADE file system; elsewhere set the matching environment variable (see the README).

paths.local (optional, git-ignored) is read when a variable is not already set in the environment. It is plain
KEY=VALUE lines, so paths.sh can source the same file; this is how PBS jobs, which do not inherit the login
environment, find DATA_ROOT.
"""
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _read_local(path):
    vals = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                vals[k.strip()] = os.path.expandvars(v.strip().strip("'\""))
    return vals


_LOCAL = _read_local(_HERE / "paths.local")


def _get(name, default=None):
    return os.environ.get(name) or _LOCAL.get(name) or default


PROJECT_ROOT = Path(_get("PROJECT_ROOT", str(_HERE)))
DATA_ROOT = Path(_get("DATA_ROOT", str(PROJECT_ROOT / "data")))

# under DATA_ROOT
DOWNSCALING_DIR = DATA_ROOT / "downscaling"
OBS_DIR = DATA_ROOT / "observations"
TRAINING_DATA_DIR = DOWNSCALING_DIR / "training_data"

# under PROJECT_ROOT
RESULTS_DIR = PROJECT_ROOT / "results"
WEIGHTED_GRIDS_DIR = PROJECT_ROOT / "weighted_grids"

# external inputs (defaults: NCAR GLADE)
CESM_INPUTDATA = Path(_get("CESM_INPUTDATA", "/glade/campaign/cesm/cesmdata/cseg/inputdata"))
JRA55_DIR = Path(_get("JRA55_DIR", str(CESM_INPUTDATA / "ocn/jra55/v1.5_noleap")))       # JRA55-do v1.5, noleap
SCRIP_DIR = Path(_get("SCRIP_DIR", str(CESM_INPUTDATA / "share/scripgrids")))            # CESM SCRIP grid files
GDEX_DIR = Path(_get("GDEX_DIR", "/glade/campaign/collections/gdex/data"))              # MESACLIP: d651007, d651009, d651030
FOSI_HR_DIR = Path(_get("FOSI_HR_DIR", "/glade/campaign/cgd/oce/projects/FOSI_BGC/HR/g.e22.TL319_t13.G1850ECOIAF_JRA_HR.4p2z.001"))
PIOMAS_GRID_DIR = Path(_get("PIOMAS_GRID_DIR", "/glade/campaign/cgd/ccr/yeager/OBS/seaice/PIOMAS"))  # grid.dat, monthly PIOMAS.hi.1978-2020.nc
CDR_DIR = Path(_get("CDR_DIR", "/glade/campaign/cesm/development/pcwg/ssmi/CDR"))         # NSIDC CDR SIC, noleap daily file
