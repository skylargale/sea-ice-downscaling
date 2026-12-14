"""
Appendix A4 (extrapolation beyond the training period): scores the MESACLIP model trained on 2000-2010
(results/REV_G_MESA_extrap, test year 2021, and results/REV_G_MESA_extrap_eval, test years 2015-2020) on the same basis
as the paper (ocean cells, coarse-zero rule, original truth after restore_raw_truth.py), with bilinear interpolation on
the same years for reference.

Per run (from eval_data/fields.npz):
  recompute_ocean_metrics.window_metrics: RMSE, MAE, bias, pattern r, gradient MAE, SSIM, IIEE (1e-4 m), coastal RMSE of the
    ensemble mean
  CRPS (K^2 estimator), corrected spread-skill overall and per thickness type (ensemble-mean bins),
  rank-histogram fraction outside the ensemble (rdeb.detection_limited ties, ideal 2/(K+1)), IIEE at 0.15 m
Writes results/revisions_2026-11/rev_G_summary.csv and prints it.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root: paths.py
from paths import PROJECT_ROOT  # noqa: E402
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

V6 = str(PROJECT_ROOT)
sys.path.insert(0, os.path.join(V6, "training"))
sys.path.insert(0, os.path.join(V6, "evaluation"))
import recompute_ocean_metrics as rom  # noqa: E402
import run_daily_eval_batch as rdeb  # noqa: E402
import functions_engressnet as fe  # noqa: E402

OUT = f"{V6}/results/revisions_2026-11"
R = f"{V6}/results"
EDGES = [0.15, 0.5, 1.0]
REG = ["open", "thin", "moderate", "thick"]


def prob_stats(fp):
    f = np.load(fp)
    P, T, M = f["preds_all_phys"], f["Y_test_phys"], f["mask_test"]
    N, K = P.shape[:2]
    w = 2 * np.arange(1, K + 1) - K - 1
    acc = {k: np.zeros(5) for k in ("n", "var", "sse")}
    crps = out = 0.0
    rng = np.random.default_rng(0)
    for i in range(0, N, 64):
        oc = M[i:i + 64, 0] <= 0.5
        e = np.moveaxis(P[i:i + 64, :, 0], 1, -1)[oc].astype(np.float64)
        y = T[i:i + 64, 0][oc].astype(np.float64)
        mu = e.mean(1); se = (mu - y) ** 2
        if K > 1:
            v = e.var(1, ddof=1)
            crps += (np.abs(e - y[:, None]).mean(1) - (np.sort(e, 1) * w).sum(1) / K ** 2).sum()
            er, tr = rdeb.detection_limited(e, y)
            below, ties = (er < tr[:, None]).sum(1), (er == tr[:, None]).sum(1)
            rk = below + rng.integers(0, ties + 1)
            out += ((rk == 0) | (rk == K)).sum()
        else:
            v = np.zeros_like(mu); crps += np.abs(mu - y).sum()
        b = np.digitize(mu, EDGES)
        for r in range(5):
            s = slice(None) if r == 4 else (b == r)
            acc["n"][r] += se[s].size; acc["var"][r] += v[s].sum(); acc["sse"][r] += se[s].sum()
    n = acc["n"]; rmse = np.sqrt(acc["sse"] / n)
    d = {"K": K, "CRPS (1 member: MAE)": crps / n[4]}
    if K > 1:
        ssr = np.sqrt((K + 1) / K * acc["var"] / n) / rmse
        d["spread-skill"] = ssr[4]
        d.update({f"SSR {r}": ssr[i] for i, r in enumerate(REG)})
        d["rank outside frac"] = out / n[4]
    # IIEE at 0.15 m for the ensemble mean / point value, same definition as Figs. 5 and 7
    H = T.shape[-2]
    hlat = f["hlat"][:H] if f["hlat"].shape[0] != H else f["hlat"]
    pm = torch.from_numpy(f["Y_pred_phys"]); tt = torch.from_numpy(T); ocean = torch.from_numpy(M[:, 0] <= 0.5)
    d["IIEE 0.15 m"] = float(fe.ice_edge_error(pm, tt, threshold=0.15, mask_bool=ocean, lat=torch.from_numpy(hlat)))
    return d


def score(run_dir, det=False):
    fp = os.path.join(run_dir, "eval_data", "fields.npz")
    m = rom.window_metrics(fp)["Deterministic (zero-noise pass)" if det else "EngressNet ensemble mean"]
    m = {f"{k}": v for k, v in m.items()}
    m["IIEE 1e-4 m"] = m.pop("IIEE")
    return {**m, **prob_stats(fp)}


def runs(batch, window=None):
    ds = sorted(d for d in glob.glob(f"{R}/{batch}/*/") if os.path.exists(os.path.join(d, "eval_data", "fields.npz")))
    return [d for d in ds if window is None or f"_{window}_" in d]


def seed_of(d):
    m = re.search(r"_s(\d)_", os.path.basename(os.path.normpath(d)))
    return int(m.group(1)) if m else 0


def table(rows, keys, name):
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/rev_{name}_per_run.csv", index=False)
    num = [c for c in df.columns if c not in keys + ["run", "seed"] and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(keys, sort=False)[num]
    summ = g.mean().round(4)
    rng_ = (g.min().round(4).astype(str) + "-" + g.max().round(4).astype(str)).add_suffix(" [min-max]")
    out = pd.concat([summ, rng_], axis=1)
    out.insert(0, "n seeds", g.size())
    out.to_csv(f"{OUT}/rev_{name}_summary.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(f"\n===== {name}"); print(summ.to_string())
    return df


# Appendix A4: the 2000-2010-trained MESACLIP model tested on each year 2015-2021
rows = []
for d in runs("REV_G_MESA_extrap") + runs("REV_G_MESA_extrap_eval"):
    yr = int(re.search(r"2000-2010_(\d{4})", d).group(1))
    s = score(d)
    bl = rom.window_metrics(os.path.join(d, "eval_data", "fields.npz"))["Bilinear"]
    rows.append({"test year": yr, "gap (yr)": yr - 2010, "run": os.path.basename(os.path.normpath(d)), **s,
                 "bilinear RMSE": bl["RMSE"], "bilinear MAE (= CRPS)": bl["MAE"], "RMSE / bilinear": s["RMSE"] / bl["RMSE"],
                 "CRPS / bilinear MAE": s["CRPS (1 member: MAE)"] / bl["MAE"]})
    print("G", yr, flush=True)
df = pd.DataFrame(rows).sort_values("test year")
df.to_csv(f"{OUT}/rev_G_summary.csv", index=False)
print("\n===== G"); print(df.drop(columns=["run"]).round(4).to_string(index=False))
