"""
Convert the NOAA/NSIDC CDR G02202 v6 daily NH yearly files (2010-2023; download/download_all.sh cdr_v6) into the layout of
the CDR v4 noleap file the PIOMAS X builders read (cdr_seaice_conc_daily_nh.cdr.noleap.19790101-20211231.nc in CDR_DIR):
  cdr_seaice_conc_daily(time, jdim, idim) in %, NaN where flagged/filled; xgrid(idim), ygrid(jdim);
  latitude/longitude(jdim, idim) from EPSG:3411 (what build_X_PIOMAS_obs_2021_daily_v3_avg.py checks against);
  noleap (Feb 29 dropped), time as a plain day index (the builders assign their own noleap dates via CDR_START/CDR_END).

Why: v4 is retired from NSIDC and ends in 2021, so the 2010-2023 PIOMAS X uses v6 for every year.
Output: $DATA_ROOT/observations/sea-ice-concentration/CDR_v6_daily/cdr_seaice_conc_daily_nh.v6.noleap.20100101-20231231.nc
If the v4 file is available (CDR_DIR), the script ends with a v6-v4 comparison over 2010-2021.

usage: python convert_cdr_v6_to_noleap.py
"""
import os
import sys

import numpy as np
import pyproj
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from paths import CDR_DIR, OBS_DIR  # noqa: E402

YEARS = range(2010, 2024)
SRC = f"{OBS_DIR}/sea-ice-concentration/CDR_v6_daily/sic_psn25_{{y}}0101-{{y}}1231_v06r00.nc"
OUT = f"{OBS_DIR}/sea-ice-concentration/CDR_v6_daily/cdr_seaice_conc_daily_nh.v6.noleap.20100101-20231231.nc"
V4 = f"{CDR_DIR}/cdr_seaice_conc_daily_nh.cdr.noleap.19790101-20211231.nc"

pieces = []
for y in YEARS:
    ds = xr.open_dataset(SRC.format(y=y))
    c = ds["cdr_seaice_conc"]  # fraction; fill (255) and out-of-range flags already NaN via _FillValue/valid_range
    c = c.where((c >= 0) & (c <= 1))
    t = ds["time"].to_index()
    c = c.isel(time=~((t.month == 2) & (t.day == 29)))
    assert c.sizes["time"] == 365, (y, c.sizes["time"])
    pieces.append((c * 100.0).astype(np.float32))
    x, yy = ds["x"].values, ds["y"].values
sic = xr.concat(pieces, "time").rename({"y": "jdim", "x": "idim"}).drop_vars(["time", "jdim", "idim"])
XC, YC = np.meshgrid(x, yy)
lon, lat = pyproj.Proj("epsg:3411")(XC, YC, inverse=True)

out = xr.Dataset({
    "cdr_seaice_conc_daily": sic.assign_attrs(units="%", long_name="NOAA/NSIDC CDR v6 sea ice concentration (x100), Feb 29 dropped"),
    "xgrid": ("idim", x.astype(np.float32)),
    "ygrid": ("jdim", yy.astype(np.float32)),
    "latitude": (("jdim", "idim"), lat),
    "longitude": (("jdim", "idim"), lon),
})
out.attrs["description"] = ("CDR G02202 v6 daily NH 2010-2023 reformatted to the v4 campaign file layout for the PIOMAS X builders "
                            "(observations/processing/convert_cdr_v6_to_noleap.py). time is a day index; noleap 2010-01-01..2023-12-31.")
enc = {"cdr_seaice_conc_daily": {"zlib": True, "complevel": 4, "chunksizes": (365, 448, 304)}}
out.to_netcdf(OUT, encoding=enc)
print("Saved", OUT, dict(out.sizes))

# QC: v6 vs v4 over the overlap (2010-2021), within the regrid box used by the builders
if not os.path.exists(V4):
    sys.exit(f"no v4 file at {V4}: skipping the v6-v4 comparison")
v4 = xr.open_dataset(V4, decode_times=False)["cdr_seaice_conc_daily"]
i0 = (2010 - 1979) * 365
lat4 = xr.open_dataset(OUT)["latitude"].values
lon4 = xr.open_dataset(OUT)["longitude"].values % 360
box = (lat4 >= 55) & (lat4 <= 85) & (lon4 >= 160) & (lon4 <= 230)
for k, yr in enumerate(range(2010, 2022)):
    a = v4.isel(time=slice(i0 + 365 * k, i0 + 365 * (k + 1))).values[:, box]
    b = out["cdr_seaice_conc_daily"].isel(time=slice(365 * k, 365 * (k + 1))).values[:, box]
    ok = np.isfinite(a) & np.isfinite(b)
    print(f"{yr}: v6-v4 mean {np.mean(b[ok] - a[ok]):+.2f} %, mean|diff| {np.mean(np.abs(b[ok] - a[ok])):.2f} %, "
          f"valid v4 {np.isfinite(a).mean():.3f} v6 {np.isfinite(b).mean():.3f}")
