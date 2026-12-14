"""
ICESat-2 reference on the 0.1 deg model grid: full-resolution IS2SITDAT4 v1 segments (~17 m) grouped by 0.1 deg grid cell
per pass (granule-beam), with both the median and the mean.

usage: python build_is2_cells.py granules   # per-granule cache (resumable: skips granules already cached)
       python build_is2_cells.py merge      # -> pass_cells.parquet, bins10km.parquet (+ same-day CDR v6 concentration)
       python build_is2_cells.py granules <worker> <nworkers>   # one of several parallel workers (submit_is2_cells.sh)
Input:  $DATA_ROOT/observations/ICESat2_IS2SITDAT4_full/ (download/download_all.sh is2_alongtrack_full)
Output: $DATA_ROOT/observations/ICESat2_IS2SITDAT4_cells/
Needs the final FOSI training run (results/FINAL2_FOSI_random1825) for the model land mask, and the CDR v6 file
(convert_cdr_v6_to_noleap.py) for the same-day concentration.

Per segment: floe segments only (ssh_flag == 0; lead segments, thickness ~0, are counted in lead_frac but excluded
from the thickness statistics), 0 <= h <= H_MAX. Cell-level QC (the "reasonable uncertainty" rule) is left to the
analysis: unc_med = median segment total uncertainty is stored, as are n_seg and extent_km (a beam crosses a cell along a
line, so short crossings are noisy; see the QC in is2_common.py).
  pass_cells: one row per (granule-beam, 0.1 deg cell) on the full 200 x 500 Y grid (60-79.9N, 170.1-220E), ocean cells.
              j, i = row/col in the EngressNet sub-domain grid (150 x 310) when inside it, else -1.
  bins10km:   one row per (granule-beam, 10 km along-track bin), same statistics, for spectra / structure functions.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

from is2_common import CDR_V6 as CDR, H_MAX, IS2_RAW as RAW, IS2C as OUT, land_mask

CACHE = f"{OUT}/per_granule"
GPS0 = np.datetime64("1980-01-06T00:00:00")
HLAT0, HLON0, NJ, NI = 60.0, 170.1, 200, 500     # full Y grid
SJ0, SI0, SNJ, SNI = 0, 79, 150, 310              # sub-domain offset inside it (lat 60.0, lon 178.0..; see below)


def _stats(df, keys):
    """Per-group thickness statistics. df has h, w (seg length m), unc, lead (bool), atd, lat, lon, t.
    track_km = summed segment length (ATL10 segments overlap, so it can exceed the crossing length);
    extent_km = along-track extent of the crossing (max - min along-track distance), the geometric support."""
    ice = df[~df.lead].assign(hw=lambda d: d.h * d.w)
    g = ice.groupby(keys, sort=False)
    out = g.agg(n_seg=("h", "size"), wsum=("w", "sum"), hwsum=("hw", "sum"), h_median=("h", "median"), h_std=("h", "std"),
                unc_med=("unc", "median"), atd_km=("atd", "mean"), atd_min=("atd", "min"), atd_max=("atd", "max"),
                lat=("lat", "mean"), lon=("lon", "mean"), time=("t", "min"))
    q = g.h.quantile([0.25, 0.75]).unstack()
    out["h_p25"], out["h_p75"] = q[0.25], q[0.75]
    out["h_mean"] = out.hwsum / out.wsum
    out["track_km"] = out.wsum / 1e3
    out["extent_km"] = out.atd_max - out.atd_min
    out = out.drop(columns=["wsum", "hwsum", "atd_min", "atd_max"])
    nl = df[df.lead].groupby(keys, sort=False).size().reindex(out.index).fillna(0).values
    out["lead_frac"] = nl / (out["n_seg"].values + nl)
    return out.reset_index()


def granules(worker=0, nworkers=1):
    os.makedirs(CACHE, exist_ok=True)
    land = land_mask()
    files = sorted(glob.glob(f"{RAW}/IS2SITDAT4_*_001.nc"))
    done = 0
    for n, f in enumerate(files):
        if n % int(nworkers) != int(worker):  # parallel workers split the granules
            continue
        tag = os.path.basename(f)[:-3]
        cp = f"{CACHE}/{tag}.parquet"
        if os.path.exists(cp):
            continue
        if os.path.getmtime(f) > __import__("time").time() - 180:  # still being written by wget (finished files carry the server date)
            continue
        try:
            ds = xr.open_dataset(f, decode_timedelta=False)
        except Exception as e:  # partially downloaded file: skip, picked up on the next run
            print("skip (unreadable, probably still downloading):", tag, e, flush=True)
            continue
        lat, lon = ds.latitude.values, ds.longitude.values % 360
        j = np.round((lat - HLAT0) / 0.1).astype(int)
        i = np.round((lon - HLON0) / 0.1).astype(int)
        m = (j >= 0) & (j < NJ) & (i >= 0) & (i < NI)
        if not m.any():
            pd.DataFrame().to_parquet(cp + ".tmp"); os.replace(cp + ".tmp", cp); continue
        jj, ii = j[m], i[m]
        oc = ~land[jj, ii]
        df = pd.DataFrame({"jf": jj[oc], "if_": ii[oc], "h": ds.ice_thickness.values[m][oc], "w": ds.seg_length.values[m][oc],
                           "unc": ds.ice_thickness_unc.values[m][oc], "lead": ds.ssh_flag.values[m][oc] > 0,
                           "atd": ds.along_track_distance.values[m][oc], "lat": lat[m][oc], "lon": lon[m][oc],
                           "t": GPS0 + (ds.gps_seconds.values[m][oc] * 1e9).astype("timedelta64[ns]")})
        df = df[np.isfinite(df.h) & (df.h >= 0) & (df.h <= H_MAX)]
        if df.empty:
            pd.DataFrame().to_parquet(cp + ".tmp"); os.replace(cp + ".tmp", cp); continue
        cells = _stats(df, ["jf", "if_"])
        df["b10"] = np.floor(df.atd / 10.0).astype(int)
        bins = _stats(df, ["b10"])
        cells["kind"], bins["kind"] = "cell", "bin10"
        out = pd.concat([cells, bins], ignore_index=True)
        out["granule"] = tag
        out.to_parquet(cp + ".tmp")
        os.replace(cp + ".tmp", cp)  # atomic: a killed run never leaves a half-written cache file
        done += 1
        if done % 500 == 0:
            print(f"{n + 1}/{len(files)} granules ({done} new)", flush=True)
    print(f"granules: {done} newly cached, {len(glob.glob(f'{CACHE}/*.parquet'))} cached of {len(files)} files on disk")


def _cdr_at(lat, lon, dates):
    from scipy.spatial import cKDTree
    ds = xr.open_dataset(CDR)
    la, lo = ds["latitude"].values, ds["longitude"].values
    box = (la > 55) & ((lo % 360) > 160) & ((lo % 360) < 230)
    jj, ii = np.where(box)
    xyz = lambda a, b: np.c_[np.cos(np.deg2rad(a)) * np.cos(np.deg2rad(b)), np.cos(np.deg2rad(a)) * np.sin(np.deg2rad(b)), np.sin(np.deg2rad(a))]
    _, k = cKDTree(xyz(la[box], lo[box])).query(xyz(lat, lon))
    d = pd.DatetimeIndex(dates)
    feb29 = (d.month == 2) & (d.day == 29)
    tidx = (d.year - 2010) * 365 + d.dayofyear - ((d.is_leap_year) & (d.month > 2)).astype(int) - 1
    sic = np.full(len(lat), np.nan)
    arr = ds["cdr_seaice_conc_daily"]
    for t in np.unique(tidx[~feb29]):
        sel = (tidx == t) & ~feb29
        f = arr.isel(time=int(t)).values
        sic[sel] = f[jj[k[sel]], ii[k[sel]]] / 100.0
    return sic


def merge():
    parts = [pd.read_parquet(p) for p in sorted(glob.glob(f"{CACHE}/*.parquet"))]
    allp = pd.concat([p for p in parts if len(p)], ignore_index=True)
    allp["date"] = allp.time.dt.floor("D")
    allp["cdr_sic"] = _cdr_at(allp.lat.values, allp.lon.values, allp.date.values)
    cells = allp[allp.kind == "cell"].drop(columns=["kind", "b10"]).copy()
    cells["jf"], cells["if_"] = cells.jf.astype(int), cells.if_.astype(int)
    # EngressNet sub-domain: Y rows 0-149 (lat 60.0-74.9), cols 80-389 (lon 178.1-209.0)
    cells["j"] = np.where(cells.jf < 150, cells.jf, -1)
    cells["i"] = np.where((cells.if_ >= 80) & (cells.if_ < 390), cells.if_ - 80, -1)
    cells["in_domain"] = (cells.j >= 0) & (cells.i >= 0)
    cells.loc[~cells.in_domain, ["j", "i"]] = -1
    cells["clat"], cells["clon"] = np.round(cells.lat).astype(int), np.round(cells.lon).astype(int)
    bins = allp[allp.kind == "bin10"].drop(columns=["kind", "jf", "if_"]).copy()
    bins["b10"] = bins.b10.astype(int)
    land = land_mask()[0:150, 80:390]
    bj = np.round((bins.lat - 60.0) / 0.1).astype(int)
    bi = np.round((bins.lon - 178.1) / 0.1).astype(int)
    ok = (bj >= 0) & (bj < 150) & (bi >= 0) & (bi < 310)
    bins["j"], bins["i"] = np.where(ok, bj, -1), np.where(ok, bi, -1)
    bins["in_domain"] = ok & ~land[bj.clip(0, 149), bi.clip(0, 309)]
    cells = cells.sort_values(["granule", "atd_km"]).reset_index(drop=True)
    bins = bins.sort_values(["granule", "b10"]).reset_index(drop=True)
    cells.to_parquet(f"{OUT}/pass_cells.parquet")
    bins.to_parquet(f"{OUT}/bins10km.parquet")
    print(f"pass_cells: {len(cells)} rows ({cells.in_domain.sum()} in the sub-domain), {cells.granule.nunique()} granule-beams, "
          f"{cells.date.nunique()} days; median n_seg {cells.n_seg.median():.0f}, extent_km {cells.extent_km.median():.2f}")
    print(f"bins10km: {len(bins)} rows ({bins.in_domain.sum()} in the sub-domain)")


if __name__ == "__main__":
    if sys.argv[1] == "granules" and len(sys.argv) == 4:
        granules(sys.argv[2], sys.argv[3])  # python build_is2_cells.py granules <worker> <nworkers>
    else:
        for s in sys.argv[1:]:
            globals()[s]()
