"""
Apply the final FOSI-trained model to PIOMAS: EngressNet trained on 1,825 random days from 2000-2020, seed 0
(results/FINAL2_FOSI_random1825), and its matched deterministic baseline (results/FINAL2_FOSI_detmse_random1825).
Inference only (NUM_EPOCHS=0), coarse-zero rule, same settings as each training run. The normalization statistics must come
from exactly the training days: TRAIN_YEARS=2000-2020, TRAIN_RANDOM_DAYS=1825, RANDOM_DAYS_SEED=<run seed>,
RANDOM_DAYS_EXCLUDE_YEARS=2021 (the training run's test year), which reproduces the run's train_day_mask.npy.

  PIOMAS 2018-2022 (ICESat-2 testbed, Table 3)  EngressNet + det-MSE  -> results/PIOMAS_2018-2022_FINAL2_FOSI{,_detmse}
  PIOMAS 2010-2023, one job per year (Fig. 12)  EngressNet            -> results/PIOMAS_2010-2023_cdrv6_FINAL2_FOSI
then, after the 2018-2022 jobs, the ICESat-2 pass-cell sampling (observations/processing/submit_alongtrack_ensemble.sh):
  $DATA_ROOT/observations/ICESat2_IS2SITDAT4_cells/eval/{final2_piomas,final2_detmse_piomas}_{cells,bins}.npz

Inputs: the per-year PIOMAS X/Y (submit_build_X_Y_PIOMAS_obs_2010-2023.sh) and their 2017-2022 concatenation
(concat_piomas_years.py); pass_cells.parquet / bins10km.parquet (observations/processing/submit_is2_cells.sh).

usage (from anywhere in the repo): python observations/inference/submit_final2_obs_inference.py [--submit]
Without --submit the qsub commands are printed only.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from paths import DOWNSCALING_DIR, PROJECT_ROOT  # noqa: E402

V6 = str(PROJECT_ROOT)
TRAINING = f"{V6}/training"
PROC = V6  # submit_alongtrack_ensemble.sh is submitted from the repo root (its -o logs/ is relative to the qsub folder)
ALONGTRACK = "observations/processing/submit_alongtrack_ensemble.sh"
D = f"{DOWNSCALING_DIR}/application_inputs"
P1822 = (f"{D}/obs_inputs_2017-2022/X_PIOMAS_obs_2017-2022_cdrv6_daily_v4_avg_coastfill.nc",
         f"{D}/obs_inputs_2017-2022/Y_PIOMAS_obs_2017-2022_cdrv6_daily_v2.nc")
SOURCES = {"FINAL2_FOSI_random1825": "eng", "FINAL2_FOSI_detmse_random1825": "det"}


def qsub(args, submit, cwd=TRAINING):
    print("qsub " + " ".join(args)[:240])
    if not submit:
        return f"DRY{len(args)}.casper-pbs"
    return subprocess.run(["qsub"] + args, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def common(rc):
    """Inference settings (qsub -v variables for training/submit_engressnet_daily*.sh) copied from a training run's
    run_config.json; the caller adds BATCH_NAME, TEST_YEARS and the test X/Y."""
    c = json.load(open(rc))
    ck = os.path.join(os.path.dirname(rc), "model_state_dict.pt")
    assert os.path.exists(ck) and c.get("train_random_days") == 1825, (rc, c.get("train_random_days"))
    sd = c["subdomain"]
    return c, {"DATA_VARIANT": "avg", "NUM_EPOCHS": 0, "TRAIN_YEARS": "2000-2020", "TRAIN_RANDOM_DAYS": 1825,
               "RANDOM_DAYS_SEED": c["seed"] if c.get("random_days_seed") is None else c["random_days_seed"],
               "RANDOM_DAYS_EXCLUDE_YEARS": "2021", "INIT_CHECKPOINT": os.path.relpath(ck, TRAINING),
               "K": c["k"], "K_EVAL": c["k_eval"], "BETA": c["beta"], "SEED": c["seed"],
               "COASTAL_WIDTH": c["coastal_width"], "COASTAL_BOOST": c["coastal_boost"],
               "LAT_MIN": int(sd["lat_min"]), "LAT_MAX": int(sd["lat_max"]), "LON_MIN": int(sd["lon_min"]), "LON_MAX": int(sd["lon_max"]),
               "DETERMINISTIC_MSE": str(bool(c.get("deterministic_mse", False))).lower(),
               "NOISE_AMP_MAP": str(bool(c.get("noise_amp_map", False))).lower(), "COARSE_ZERO": "true",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def main():
    a = argparse.ArgumentParser(); a.add_argument("--submit", action="store_true"); a = a.parse_args()
    leaves, steps = [], []
    for src, short in SOURCES.items():
        (rc,) = glob.glob(f"{V6}/results/{src}/*/run_config.json")
        c, v = common(rc)
        batch = "PIOMAS_2018-2022_FINAL2_FOSI" + ("_detmse" if short == "det" else "")
        vv = {**v, "BATCH_NAME": batch, "TEST_YEARS": "2018-2022", "TEST_X_PATH": P1822[0], "TEST_Y_PATH": P1822[1]}
        leaves.append(qsub(["-N", f"I2{short}pio", "-m", "n", "-l", "walltime=03:00:00",
                            "-v", ",".join(f"{k}={x}" for k, x in vv.items()), "submit_engressnet_daily.sh"], a.submit))
        steps.append(f"cells:{batch}:final2_{'detmse_' if short == 'det' else ''}piomas")
        if short == "eng":
            for year in range(2010, 2024):
                x = f"{D}/piomas_2010-2023/X_PIOMAS_obs_{year}_cdrv6_daily_v4_avg_coastfill.nc"
                y = f"{D}/piomas_2010-2023/Y_PIOMAS_obs_{year}_cdrv6_daily_v2.nc"
                assert os.path.exists(x) and os.path.exists(y), (x, y)
                vv = {**v, "BATCH_NAME": "PIOMAS_2010-2023_cdrv6_FINAL2_FOSI", "TEST_YEARS": year, "TEST_X_PATH": x, "TEST_Y_PATH": y}
                qsub(["-N", f"P2_{year}", "-m", "n", "-l", "walltime=01:30:00",
                      "-v", ",".join(f"{k}={xx}" for k, xx in vv.items()), "submit_engressnet_daily.sh"], a.submit)
    for p in P1822:
        assert os.path.exists(p), p
    smp = qsub(["-N", "final2_cells", "-W", "depend=afterok:" + ":".join(j.split(".")[0] for j in leaves),
                "-l", "walltime=08:00:00", "-v", f"STEPS={' '.join(steps)}", ALONGTRACK], a.submit, PROC)
    print(f"ICESat-2 inference jobs {leaves} | sampling {smp} | steps {steps}")


if __name__ == "__main__":
    main()
