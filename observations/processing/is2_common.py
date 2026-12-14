"""
Shared definitions for the ICESat-2 testbed (Table 3, Figs. 9 and 12, supplementary ICESat-2 figures).

Locations (under DATA_ROOT/observations, see paths.py):
  IS2_RAW  ICESat2_IS2SITDAT4_full/   full-resolution IS2SITDAT4 v1 granules (download/download_all.sh is2_alongtrack_full)
  IS2C     ICESat2_IS2SITDAT4_cells/  pass_cells.parquet, bins10km.parquet (build_is2_cells.py)
  EV2      ICESat2_IS2SITDAT4_cells/eval/  model estimates sampled at the pass-cells and bins
           (extract_alongtrack_ensemble.py cells, extract_cice_at_is2.py)
  CDR_V6   NOAA/NSIDC CDR v6 daily concentration, 2010-2023, noleap (convert_cdr_v6_to_noleap.py)

QC (applied in the analysis, not when the tables are built):
  pass-cells: extent_km >= 2, n_seg >= 20, unc_med <= UNC_MAX;  10 km bins: n_seg >= 20, unc_med <= UNC_MAX.

ICESat-2 measurement-noise model (noise_fn): the random error sigma(h) is estimated from the along-track structure function
of contiguous 10 km bins, D(n) = <(h(x+n) - h(x))^2>, with sigma^2 = (2 D(1) - D(2)) / 2 per thickness bin, which removes the
linear part of the true signal. It is used to subtract measurement noise from observed within-cell variability and to add it
to the model spread in the spread/error ratio.

PCD, BIN, qcC and qcB are read on first use, so build_is2_cells.py can import this module before the tables exist.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from paths import OBS_DIR, RESULTS_DIR  # noqa: E402

IS2_RAW = f"{OBS_DIR}/ICESat2_IS2SITDAT4_full"
IS2C = f"{OBS_DIR}/ICESat2_IS2SITDAT4_cells"
EV2 = f"{IS2C}/eval"
CDR_V6 = f"{OBS_DIR}/sea-ice-concentration/CDR_v6_daily/cdr_seaice_conc_daily_nh.v6.noleap.20100101-20231231.nc"

H_MAX = 10.0   # segments with thickness outside [0, H_MAX] m are dropped
UNC_MAX = 1.0  # pass-cells / bins whose median segment uncertainty exceeds this (m) fail QC

# structure-function / spectrum settings: windows of L contiguous 10 km bins
L, DX = 16, 10.0
HBINS = [0, 0.6, 1.0, 1.5, 2.0, 3.0, 99]


def land_mask():
    """Model land mask on the full 0.1 deg Y grid (200 x 500), True = land, taken from the final FOSI training run
    (results/FINAL2_FOSI_random1825); identical for every FOSI-grid run."""
    (f,) = glob.glob(f"{RESULTS_DIR}/FINAL2_FOSI_random1825/*/eval_data/fields.npz")
    return np.load(f)["land_mask"][0, 0] > 0.5


_T = {}


def _tables():
    if not _T:
        pcd = pd.read_parquet(f"{IS2C}/pass_cells.parquet").query("in_domain").reset_index(drop=True)
        b = pd.read_parquet(f"{IS2C}/bins10km.parquet").query("in_domain").reset_index(drop=True)
        _T.update(PCD=pcd, BIN=b,
                  qcC=((pcd.extent_km >= 2.0) & (pcd.n_seg >= 20) & (pcd.unc_med <= UNC_MAX)).values,
                  qcB=((b.n_seg >= 20) & (b.unc_med <= UNC_MAX)).values)
    return _T


def __getattr__(name):  # PCD, BIN, qcC, qcB: in-domain pass-cells / 10 km bins and their QC masks
    if name in ("PCD", "BIN", "qcC", "qcB"):
        return _tables()[name]
    raise AttributeError(name)


def contiguous_windows(mask):
    """Row indices (into BIN) of non-overlapping runs of L consecutive 10 km bins on one granule-beam, all passing mask."""
    b = _tables()["BIN"]
    g, k = b.granule.values, b.b10.values
    wins, run = [], []
    for idx in range(len(b)):
        if mask[idx] and run and g[idx] == g[run[-1]] and k[idx] == k[run[-1]] + 1:
            run.append(idx)
        else:
            run = [idx] if mask[idx] else []
        if len(run) == L:
            wins.append(np.array(run)); run = []
    return np.array(wins, dtype=int).reshape(-1, L)


def structure(series, nmax=8):
    """Structure function D(n), n = 1..nmax bins, of rows of `series` (windows x L)."""
    return np.array([np.mean((series[:, n:] - series[:, :-n]) ** 2) for n in range(1, nmax + 1)])


def noise_fn(yb, Wi):
    """ICESat-2 random error sigma(h) (m) from bin thickness yb over windows Wi (contiguous_windows), per HBINS thickness
    class with >= 30 windows; returns a function of h (linear interpolation between class medians)."""
    hm = yb[Wi].mean(1)
    c, s = [], []
    for a, b in zip(HBINS[:-1], HBINS[1:]):
        sel = (hm >= a) & (hm < b)
        if sel.sum() >= 30:
            D = structure(yb[Wi[sel]], 2)
            c.append(np.median(hm[sel])); s.append(np.sqrt(max(2 * D[0] - D[1], 0) / 2))
    return lambda h: np.interp(np.asarray(h, float), c, s)
