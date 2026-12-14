"""Joins the historical (build_X_Y_from_MESA-HR_daily.py) and RCP8.5 (build_X_Y_from_MESA-HR_daily_rcp85.py) daily MESACLIP
X/Y files into the continuous files training reads (step 3 of the MESACLIP training data; see the README):
    $DATA_ROOT/downscaling/training_data/X_MESA_HR_daily_{interp,avg}.nc, Y_MESA_HR_daily.nc

Members: the RCP8.5 build has 6 members (.004, .005, .006, .007, .008, .010; RCP index 0-5), the historical build 9
(.002-.010; index 0-8). The same 6 are kept before 2006 too, so every training day draws on one ensemble:
    RCP index 0..5 -> historical index 2, 3, 4, 5, 6, 8      (HIST_TO_RCP_ENSEMBLE_IDX)

Time: the output starts at TIME_START (1999-01-01); the earliest training day is in 2000 and the full historical record
back to 1920 is not needed. The historical part ends the day before the first RCP8.5 day.

Boundary days: any time step that contains a NaN is dropped on either side of the join. Two exist: the historical X's last
day (2006-01-01, all NaN) and the RCP8.5 X's first day (2006-01-01, two of three channels NaN, the scenario branch point).
Every channel has already had fillna(0) for cells outside the regridders' coverage, so a remaining NaN is missing data.
Because X has NaN days that Y does not, X (interp), X (avg) and Y are then aligned on their common dates
(xr.align join="inner"), which the training code needs: it indexes X and Y with the same time positions.

Run by submit_stitch_MESA_HR_daily.sh.
"""
import os
import sys

import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root: paths.py
from paths import TRAINING_DATA_DIR  # noqa: E402

HIST_DIR = f"{TRAINING_DATA_DIR}/mesa_hist_1920-2005"
RCP_DIR = f"{TRAINING_DATA_DIR}/mesa_rcp85_2006-2025"
DATA_DIR = str(TRAINING_DATA_DIR)
TIME_START = "1999-01-01"

HIST_TO_RCP_ENSEMBLE_IDX = [2, 3, 4, 5, 6, 8]  # HIST idx for RCP idx 0..5


def drop_fully_nan_time(da, label):
    """Drops every time step with any NaN cell (see the module docstring for the two boundary days this catches).
    Applied to both sides of the join rather than hard-coding either date."""
    non_time_dims = [d for d in da.dims if d != "time"]
    bad_time = da.isnull().any(dim=non_time_dims).compute()
    n_bad = int(bad_time.sum())
    if n_bad > 0:
        bad_times = da["time"].values[bad_time.values]
        print(f"  Dropping {n_bad} NaN-containing {label} timestep(s): {bad_times}")
        da = da.sel(time=~bad_time)
    return da


def stitch_one(hist_path, rcp_path, var_name):
    """Builds the stitched (HIST+RCP8.5, NaN-timesteps dropped) DataArray
    for one variable/method, but does NOT save it yet -- callers must
    re-align every variable's output to a common time intersection first
    (see module docstring)."""
    hist_ds = xr.open_dataset(hist_path)
    rcp_ds = xr.open_dataset(rcp_path)

    hist_da = hist_ds[var_name].isel(ensemble=HIST_TO_RCP_ENSEMBLE_IDX)
    hist_da = hist_da.assign_coords(ensemble=rcp_ds["ensemble"].values)

    rcp_first_time = rcp_ds["time"].values[0]
    hist_da = hist_da.sel(time=slice(TIME_START, None))
    hist_da = hist_da.sel(time=hist_da["time"] < rcp_first_time)
    hist_da = drop_fully_nan_time(hist_da, f"HIST {var_name}")

    rcp_da = drop_fully_nan_time(rcp_ds[var_name], f"RCP8.5 {var_name}")

    combined = xr.concat([hist_da, rcp_da], dim="time")
    combined.name = var_name
    combined.attrs["description"] = (
        (hist_ds[var_name].attrs.get("description", "")) +
        " | Stitched HIST+RCP8.5, 6-member intersection (.004/.005/.006/.007/.008/.010), "
        f"time >= {TIME_START}."
    )
    combined.load()  # materialize before closing the source datasets
    hist_ds.close()
    rcp_ds.close()
    return combined


x_interp = stitch_one(f"{HIST_DIR}/X_MESA_HR_HIST_daily_interp.nc", f"{RCP_DIR}/X_MESA_HR_RCP85_daily_interp.nc", "X")
x_avg = stitch_one(f"{HIST_DIR}/X_MESA_HR_HIST_daily_avg.nc", f"{RCP_DIR}/X_MESA_HR_RCP85_daily_avg.nc", "X")
y = stitch_one(f"{HIST_DIR}/Y_MESA_HR_HIST_daily.nc", f"{RCP_DIR}/Y_MESA_HR_RCP85_daily.nc", "Y")

print(f"\nPre-alignment shapes: X(interp)={x_interp.shape}, X(avg)={x_avg.shape}, Y={y.shape}")

# Re-align to the common time intersection (see module docstring): each
# variable/method dropped its own NaN timesteps independently, which is not
# guaranteed to leave X and Y (or even X-interp and X-avg) with identical
# time axes. run_pipeline requires X and Y to share the same time index
# positionally, so this is not optional.
#
# exclude=["channel", "ensemble", "lat", "lon"] is required:
# X's channel coordinate is string-labeled (['hi_d','aice_d','U10'], dtype
# <U6) while Y's is integer ([0], dtype int64) -- letting xr.align touch
# "channel" too would try to inner-join two disjoint label sets of
# incompatible dtypes, silently producing an empty (0-length) channel
# dimension instead of erroring. Only "time" should ever need reconciling
# here; ensemble/lat/lon are already identical by construction.
x_interp, x_avg, y = xr.align(x_interp, x_avg, y, join="inner", exclude=["channel", "ensemble", "lat", "lon"])
print(f"Post-alignment shapes (must all share the same time length): "
      f"X(interp)={x_interp.shape}, X(avg)={x_avg.shape}, Y={y.shape}")
assert x_interp.sizes["time"] == x_avg.sizes["time"] == y.sizes["time"], "alignment failed to equalize time length"

x_interp.to_netcdf(f"{DATA_DIR}/X_MESA_HR_daily_interp.nc")
print(f"Saved X_MESA_HR_daily_interp.nc: shape={x_interp.shape}, "
      f"time {str(x_interp.time.values[0])} to {str(x_interp.time.values[-1])}")
x_avg.to_netcdf(f"{DATA_DIR}/X_MESA_HR_daily_avg.nc")
print(f"Saved X_MESA_HR_daily_avg.nc: shape={x_avg.shape}, "
      f"time {str(x_avg.time.values[0])} to {str(x_avg.time.values[-1])}")
y.to_netcdf(f"{DATA_DIR}/Y_MESA_HR_daily.nc")
print(f"Saved Y_MESA_HR_daily.nc: shape={y.shape}, "
      f"time {str(y.time.values[0])} to {str(y.time.values[-1])}")

print("\nVerifying combined files (NaN check in time chunks, to keep memory low)...")
for method in ("interp", "avg"):
    x = xr.open_dataset(f"{DATA_DIR}/X_MESA_HR_daily_{method}.nc", chunks={"time": 500}).X
    print(f"X ({method}):", x.shape, "NaN:", bool(x.isnull().any().compute()))
y_check = xr.open_dataset(f"{DATA_DIR}/Y_MESA_HR_daily.nc", chunks={"time": 500}).Y
print("Y:", y_check.shape, "NaN:", bool(y_check.isnull().any().compute()))
print("Y time range:", str(y_check.time.values[0]), "to", str(y_check.time.values[-1]))
assert y_check.sizes["time"] == xr.open_dataset(f"{DATA_DIR}/X_MESA_HR_daily_interp.nc").sizes["time"], \
    "X/Y time length mismatch survived to disk -- alignment bug"
