"""
Concatenate the per-year PIOMAS application inputs (submit_build_X_Y_PIOMAS_obs_2010-2023.sh) into the multi-year X/Y pair
the ICESat-2 testbed runs on:
  application_inputs/obs_inputs_2017-2022/X_PIOMAS_obs_2017-2022_cdrv6_daily_v4_avg_coastfill.nc
  application_inputs/obs_inputs_2017-2022/Y_PIOMAS_obs_2017-2022_cdrv6_daily_v2.nc
The inference runs select 2018-2022 from it with TEST_YEARS (submit_final2_obs_inference.py).

usage: python concat_piomas_years.py [--years 2017-2022] [--out-dir DIR]
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from paths import DOWNSCALING_DIR  # noqa: E402

SRC = f"{DOWNSCALING_DIR}/application_inputs/piomas_2010-2023"
FILES = {"X": "X_PIOMAS_obs_{y}_cdrv6_daily_v4_avg_coastfill.nc", "Y": "Y_PIOMAS_obs_{y}_cdrv6_daily_v2.nc"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--years", default="2017-2022")
    p.add_argument("--out-dir", default=f"{DOWNSCALING_DIR}/application_inputs/obs_inputs_2017-2022")
    a = p.parse_args()
    y0, y1 = (int(v) for v in a.years.split("-"))
    os.makedirs(a.out_dir, exist_ok=True)
    for var, pat in FILES.items():
        parts = [xr.open_dataset(f"{SRC}/{pat.format(y=y)}", decode_times=False) for y in range(y0, y1 + 1)]
        # each year's time axis is "days since <year>-01-01" (noleap): re-express on the first year's axis
        for k, ds in enumerate(parts):
            ds["time"] = ds["time"] + 365 * k
            ds["time"].attrs = parts[0]["time"].attrs
        out = xr.concat(parts, "time", data_vars="minimal", coords="minimal", compat="override", combine_attrs="override")
        out.attrs = {"description": f"Concatenation of {pat.format(y='<y>')}, {y0}-{y1}",
                     "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}
        path = f"{a.out_dir}/{pat.replace('_{y}_', f'_{y0}-{y1}_').format()}"
        out.to_netcdf(path)
        print("Saved", path, dict(out.sizes))


if __name__ == "__main__":
    main()
