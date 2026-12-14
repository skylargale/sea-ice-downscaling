"""
CICE ceiling: the training targets' own 0.1 deg thickness sampled at the ICESat-2 pass-cells and 10 km bins
(rows = the in-domain rows of pass_cells.parquet / bins10km.parquet, same order as the *_cells/_bins.npz model files), to
see how much fine-scale variability a CICE-trained model could ever learn.
  FOSI-HR (JRA55-forced, same weather as the observations): Y_FOSI_HR_JRA55_daily.nc (the FOSI training target),
      2018-10 .. 2021-12. FOSI stamps each day at its end, so calendar day d is the label d + 1.
  MESACLIP-HR (free-running, 6 members): Y_MESA_HR_daily.nc, same calendar day (only the season matters here).
Output: {IS2C}/eval/cice_truth_{cells,bins}.npz with fosi (n,) and mesa (n, 6); NaN where no model day.
Used for the sub-grid variability bars (Fig. 12 / supplement, figures/figures_v2/make_v2_figures.py subgrid_values).

usage: python extract_cice_at_is2.py     (submit_cice_ceiling.sh)
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from paths import TRAINING_DATA_DIR  # noqa: E402
from is2_common import IS2C  # noqa: E402


def sample(Ypath, rows_j, rows_i, dates, shift_days, members):
    Y = xr.open_dataset(Ypath)["Y"]
    tidx = pd.Index([(t.year, t.month, t.day) for t in Y["time"].values])
    want = pd.DatetimeIndex(dates) + pd.Timedelta(days=shift_days)
    keys = [(d.year, d.month, d.day) for d in want]
    k = tidx.get_indexer(keys)
    out = np.full((len(dates), len(members)), np.nan, np.float32)
    uk = np.unique(k[k >= 0])
    for c0 in range(0, len(uk), 200):  # read 200 days at a time
        chunk = uk[c0:c0 + 200]
        arr = Y.isel(time=chunk, channel=0).isel(ensemble=members).values  # (E, t, 200, 500)
        pos = {t: n for n, t in enumerate(chunk)}
        sel = np.isin(k, chunk)
        r = np.where(sel)[0]
        tt = np.array([pos[x] for x in k[r]])
        out[r] = arr[:, tt, rows_j[r], rows_i[r]].T
        print(Ypath.split("/")[-1], f"{c0 + len(chunk)}/{len(uk)} days", flush=True)
    return out


def main():
    pc = pd.read_parquet(f"{IS2C}/pass_cells.parquet").query("in_domain").reset_index(drop=True)
    b = pd.read_parquet(f"{IS2C}/bins10km.parquet").query("in_domain").reset_index(drop=True)
    tabs = {"cells": (pc.jf.values.astype(int), pc.if_.values.astype(int), pc.date.values),
            "bins": (b.j.values.astype(int), b.i.values.astype(int) + 80, b.date.values)}  # bins: sub-domain -> full grid
    for name, (jj, ii, dates) in tabs.items():
        fosi = sample(f"{TRAINING_DATA_DIR}/Y_FOSI_HR_JRA55_daily.nc", jj, ii, dates, 1, [0])[:, 0]
        mesa = sample(f"{TRAINING_DATA_DIR}/Y_MESA_HR_daily.nc", jj, ii, dates, 0, list(range(6)))
        os.makedirs(f"{IS2C}/eval", exist_ok=True)
        np.savez(f"{IS2C}/eval/cice_truth_{name}.npz", fosi=fosi, mesa=mesa)
        print(f"cice_truth_{name}: FOSI finite {np.isfinite(fosi).mean():.1%}, MESA finite {np.isfinite(mesa[:, 0]).mean():.1%}")


if __name__ == "__main__":
    main()
