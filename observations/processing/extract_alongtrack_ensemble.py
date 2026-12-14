"""
Sample downscaled estimates (full ensembles, not just the mean) at the ICESat-2 pass-cells and 10 km along-track bins on the
same day (build_is2_cells.py), for the ICESat-2 testbed scores (Table 3, Figs. 9 and 12, supplement).

usage: python extract_alongtrack_ensemble.py cells <BATCH> <NAME>
    BATCH  a results/ batch of PIOMAS-applied runs (e.g. PIOMAS_2018-2022_FINAL2_FOSI)
    NAME   output name -> {IS2C}/eval/<NAME>_cells.npz and <NAME>_bins.npz, each with
           members (n, n_unit * K)  all ensemble members of every ensemble unit (float32)
           ensmean (n, n_unit)      per-unit ensemble mean; bilinear / truth (n,) means over units
           windows (unit labels), K, batch
    Rows = the in-domain rows of pass_cells.parquet / bins10km.parquet, in file order. An ensemble unit is one run
    configuration (training window + seed); a unit may be split over per-year runs or be one multi-year run.
    Usually run through submit_alongtrack_ensemble.sh.

Nearest-cell sampling only (no regridding). Days without a model run (e.g. Feb 29, noleap models) get NaN.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from paths import RESULTS_DIR  # noqa: E402
from is2_common import IS2C  # noqa: E402


def _sample(batch_name, tables):
    """All ensemble members of every run in a batch at every row of each table (DataFrames with date, j, i).
    An ensemble 'unit' is one run config (training window + seed); a unit may be split over per-year runs or be one
    multi-year run. Each fields.npz is loaded once for all tables. Returns one dict of arrays per table."""
    runs = sorted(glob.glob(f"{RESULTS_DIR}/{batch_name}/*/eval_data/fields.npz"))
    info = []
    for f in runs:
        cfg = json.load(open(f"{os.path.dirname(os.path.dirname(f))}/run_config.json"))
        info.append((f"{cfg['train_years'][0]}-{cfg['train_years'][-1]}_s{cfg.get('seed', 0)}", f))
    units = sorted({u for u, _ in info})
    res = [dict(members=None, ensmean=None, bil=np.zeros(len(t)), tru=np.zeros(len(t)), n=np.zeros(len(t))) for t in tables]
    dates = [pd.DatetimeIndex(t.date.values) for t in tables]
    K = None
    for u_i, u in enumerate(units):
        for f in [ff for uu, ff in info if uu == u]:
            t = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(f.replace("fields.npz", "sample_times.csv"))["time"]))
            if not any((t.get_indexer(d) >= 0).any() for d in dates):
                continue  # run covers no observed day: don't read its (large) fields
            z = np.load(f)
            P = z["preds_all_phys"]  # (T, K, 1, 150, 310)
            K = P.shape[1]
            M, B, T_ = z["Y_pred_phys"], z["Y_base_phys"], z["Y_test_phys"]
            for tab, d, rr in zip(tables, dates, res):
                k = t.get_indexer(d)
                r = np.where(k >= 0)[0]
                if not len(r):
                    continue
                kk, jj, ii = k[r], tab.j.values[r], tab.i.values[r]
                if rr["members"] is None:
                    rr["members"] = np.full((len(tab), len(units) * K), np.nan, np.float32)
                    rr["ensmean"] = np.full((len(tab), len(units)), np.nan, np.float32)
                rr["members"][r, u_i * K:(u_i + 1) * K] = P[kk, :, 0, jj, ii]
                rr["ensmean"][r, u_i] = M[kk, 0, jj, ii]
                rr["bil"][r] += B[kk, 0, jj, ii]
                rr["tru"][r] += T_[kk, 0, jj, ii]
                rr["n"][r] += 1
            print(f"{u} {os.path.basename(os.path.dirname(os.path.dirname(f)))} sampled", flush=True)
            del P, z, M, B, T_
    for rr in res:
        with np.errstate(invalid="ignore"):
            rr["bil"], rr["tru"] = rr["bil"] / rr["n"], rr["tru"] / rr["n"]
        rr["bil"][rr["n"] == 0] = np.nan
        rr["tru"][rr["n"] == 0] = np.nan
    return res, units, K


def _save(path, rr, units, K, batch_name):
    np.savez(path, members=rr["members"], ensmean=rr["ensmean"], bilinear=rr["bil"].astype(np.float32),
             truth=rr["tru"].astype(np.float32), windows=np.array(units), K=K, batch=batch_name)
    print(f"Saved {path}: members {rr['members'].shape}, units {units}, rows covered by every unit: {(rr['n'] == len(units)).mean():.3%}")


def cells(batch_name, name):
    """Pass-cells and 10 km along-track bins inside the sub-domain -> {IS2C}/eval/<name>_{cells,bins}.npz."""
    pc = pd.read_parquet(f"{IS2C}/pass_cells.parquet")
    b10 = pd.read_parquet(f"{IS2C}/bins10km.parquet")
    pc, b10 = pc[pc.in_domain].reset_index(drop=True), b10[b10.in_domain].reset_index(drop=True)
    (rc, rb), units, K = _sample(batch_name, [pc, b10])
    assert K is not None, f"no run of {batch_name} covers an ICESat-2 day"
    os.makedirs(f"{IS2C}/eval", exist_ok=True)
    _save(f"{IS2C}/eval/{name}_cells.npz", rc, units, K, batch_name)
    _save(f"{IS2C}/eval/{name}_bins.npz", rb, units, K, batch_name)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "cells":
        sys.exit(__doc__)
    cells(sys.argv[2], sys.argv[3])
