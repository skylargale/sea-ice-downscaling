# EngressNet: probabilistic downscaling of Arctic sea ice thickness

Code for *Conditional Probabilistic Downscaling of Arctic Sea Ice Thickness for Coastal Applications*
(Gale, Bitz, Holland, Shen and Gagne).

EngressNet downscales daily sea ice thickness (SIT) from a 1° grid to a 0.1° grid over coastal Alaska (60–75°N,
178°E–151°W, 150 × 310 cells). It is a U-Net that predicts the residual over bilinear upsampling of the coarse SIT. Each of
its four decoder stages adds its own spatially correlated Gaussian noise, and it is trained with an energy score, so every
forward pass is one plausible fine-scale realization and repeated passes form a calibrated ensemble. It is trained in a
perfect-model setting on two high-resolution CESM simulations (FOSI_BGC and MESACLIP), then applied to PIOMAS reanalysis
and checked against ICESat-2.

## Citation

If you use this code, please cite the paper:

> Gale, S., Bitz, C. M., Holland, M., Shen, X., and Gagne II, D. J. (2026). Conditional Probabilistic Downscaling of Arctic
> Sea Ice Thickness for Coastal Applications.

## Repository layout

| Folder | Contents |
|---|---|
| `training/` | `functions_engressnet.py` (data loading, model, loss, training and evaluation), `train_engressnet.py` (command-line entry point), PBS templates `submit_engressnet_daily.sh` (FOSI) and `submit_engressnet_daily_mesa.sh` (MESACLIP), `submit_final2_training.sh` (all final-model runs), `submit_sensitivity_final2.sh` (Appendix sensitivity runs), `submit_extrapolation_a4.sh` (Appendix A4 runs), `submit_ksweep.py` (ensemble-size re-inference). |
| `processing/` | Builders for the training pairs (`build_X_Y_from_FOSI-HR_daily.py`; MESACLIP in three steps: `build_X_Y_from_MESA-HR_daily.py` (historical), `build_X_Y_from_MESA-HR_daily_rcp85.py` (RCP8.5), `stitch_MESA_HR_daily_hist_rcp85.py` (join)), the PIOMAS testbed inputs (`convert_PIOMAS_hiday_raw.py`, then `build_X_Y_PIOMAS_obs_2021_daily.py` → `build_X_Y_PIOMAS_obs_2021_daily_v2_landfixed.py` → `build_X_PIOMAS_obs_2021_daily_v3_avg.py`; the year is set with `PIOMAS_YEAR`/`FILE_TAG` and all years are run by `observations/inference/submit_build_X_Y_PIOMAS_obs_2010-2023.sh`), the conservative-truth targets for the sensitivity test (`build_conservative_2021.py`) and other observational inputs (`build_input_swap.py`). The other builders each have a `submit_*.sh`. |
| `evaluation/` | Evaluation of saved runs: `run_daily_eval_batch.py` (per-run tables and figures), `build_4window_aggregate_figures.py` (summary files used by the figures), `recompute_ocean_metrics.py` and `recompute_spread_skill.py` (ocean-cell metrics), `restore_raw_truth.py` (writes the unrounded truth into saved outputs), `member_metrics.py`. |
| `evaluation/revisions/` | The final-model evaluation chain and every analysis behind the paper's numbers, figures and tables (see the table below). `final_set.py` names the result folders of the final model. |
| `figures/` | `build_engressnet_schematic.py` (Fig. 4) and `build_piomas_fosi_mesa_seasonal_cycle.py` (Fig. 11 input). |
| `figures/figures_v2/` | All other paper figures: `build_figure_data.py` (figure data), `make_v2_figures.py` (every figure, in `# %%` cells; `make_figures.ipynb` is generated from it), `submit_make_v2_figures.sh`. |
| `observations/download/` | `download_all.sh` (PIOMAS daily, CDR v6, ICESat-2 IS2SITDAT4; `submit_download.sh`), `is2sitdat4_full_urls.txt` (the exact ICESat-2 granules used), `cmr_granules.py` (lists granules from NASA CMR). |
| `observations/processing/` | ICESat-2 testbed: `convert_cdr_v6_to_noleap.py` (CDR v6 in the builders' layout), `build_is2_cells.py` (ICESat-2 segments → 0.1° pass-cells and 10 km bins), `extract_alongtrack_ensemble.py` (model ensembles sampled at the pass-cells), `extract_cice_at_is2.py` (CICE truth at the pass-cells), `is2_common.py` (shared QC and ICESat-2 noise model), with `submit_*.sh`. |
| `observations/inference/` | PIOMAS inputs for 2010–2023 (`submit_build_X_Y_PIOMAS_obs_2010-2023.sh`, `concat_piomas_years.py`) and the drivers that run the trained models on them (`submit_final2_obs_inference.py`, `submit_seedens_obs_inference.py`). |

`paths.py` and `paths.sh` hold every file-system location (see Setup).

## Data

None of the data are in this repository. Download them, then point `DATA_ROOT` at the folder that holds them (see Setup).

| Input | Used for | Source |
|---|---|---|
| MESACLIP (CESM1.3, 0.1° ocean/sea ice, 0.25° atmosphere), historical 1999–2005 | Training pairs (SIT, SIC, daily max 10 m wind) | NSF NCAR Geoscience Data Exchange d651007, [doi:10.5065/7N1X-K278](https://doi.org/10.5065/7N1X-K278) |
| MESACLIP, RCP8.5 2006–2025 (2006–2021 used) | Training pairs and 2021 test year | NSF NCAR GDEX d651009, [doi:10.5065/PNCR-5S34](https://doi.org/10.5065/PNCR-5S34) |
| FOSI_BGC (CESM2 forced ocean–sea ice, 0.1°, JRA55-do forced), case `g.e22.TL319_t13.G1850ECOIAF_JRA_HR.4p2z.001` | Training pairs (SIT, SIC) | Described in Yeager et al. (2022), *Geosci. Model Dev.*, 15, 6451–6493, [doi:10.5194/gmd-15-6451-2022](https://doi.org/10.5194/gmd-15-6451-2022) |
| JRA55-do v1.5 | FOSI wind predictors (daily mean U10, V10) and PIOMAS-testbed winds | input4MIPs on the Earth System Grid Federation |
| PIOMAS v2.1 daily thickness (`hiday`) | Testbed input SIT | University of Washington Polar Science Center, <https://pscfiles.apl.washington.edu/zhang/PIOMAS/data/v2.1/hiday/> |
| NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice Concentration, version 6 (G02202) | Testbed input SIC | NSIDC, [doi:10.7265/b18j-z797](https://doi.org/10.7265/b18j-z797) |
| ICESat-2 L4 Along-Track Sea Ice Thickness, version 1 (IS2SITDAT4) | Testbed evaluation | NASA NSIDC DAAC, [doi:10.5067/JTI5YG3S6VAJ](https://doi.org/10.5067/JTI5YG3S6VAJ) |

The scripts expect this layout:

```
$DATA_ROOT/
  downscaling/
    training_data/          X_FOSI_HR_JRA55_daily_{avg,interp}.nc, Y_FOSI_HR_JRA55_daily.nc,
                            X_MESA_HR_daily_{avg,interp}.nc, Y_MESA_HR_daily.nc   (written by processing/)
      mesa_hist_1920-2005/  mesa_rcp85_2006-2025/   MESACLIP intermediate files, joined into the two above
    application_inputs/     piomas_2010-2023/      per-year PIOMAS testbed inputs
                            obs_inputs_2017-2022/  the same, joined for 2017-2022   (both written by observations/inference/)
    ancillary/maps/         etopo2_2006apr.nc  (ETOPO2 relief, map backgrounds only)
  observations/             (raw files fetched by observations/download/download_all.sh)
    PIOMAS_daily/           hiday.H<year> (raw), PIOMAS_hiday_<year>.nc (processing/convert_PIOMAS_hiday_raw.py),
                            utilities/io.dat_360_120.output (PIOMAS land mask, from the PIOMAS site)
    sea-ice-concentration/CDR_v6_daily/   CDR v6 yearly files and the joined noleap file
    ICESat2_IS2SITDAT4_full/              IS2SITDAT4 granules (~200 GB)
    ICESat2_IS2SITDAT4_cells/             pass_cells.parquet, bins10km.parquet, eval/ (observations/processing/)
```

The raw model and reanalysis files are read from their own locations. Each has an environment variable, and each
defaults to its path on NCAR's GLADE file system: `GDEX_DIR` (MESACLIP), `FOSI_HR_DIR`, `JRA55_DIR`, `CESM_INPUTDATA` /
`SCRIP_DIR` (CESM grid files), `PIOMAS_GRID_DIR` (PIOMAS `grid.dat`) and `CDR_DIR`.

## Setup

```bash
conda env create -f environment.yml          # Linux, CUDA 12.1 build of PyTorch
conda activate seaice-downscaling

echo "DATA_ROOT=/path/to/data" > paths.local  # read by paths.py and paths.sh; or export DATA_ROOT
mkdir -p logs                                # PBS output (all jobs write here)
```

`results/` (trained models and their outputs), `weighted_grids/` (cached xESMF weights) and `logs/` are created in the
repository folder.

The job scripts are PBS scripts for NCAR's Casper system (`#PBS -q casper`, V100 GPUs, `module load conda`). Before
submitting, set your allocation and e-mail in their headers:

```bash
grep -rl '<PROJECT_CODE>' --include='*.sh' . | xargs sed -i 's/<PROJECT_CODE>/YOUR_CODE/; s/<EMAIL>/you@example.org/'
```

Submit jobs from the repository root unless a step below says otherwise.

## Reproducing the paper

### Final configuration

| Setting | Value |
|---|---|
| Training data | 1,825 days drawn at random from 2000–2020 (`TRAIN_RANDOM_DAYS=1825`, `RANDOM_DAYS_SEED=0`); test year 2021 |
| Coarse input | Area-averaged onto the 1° grid (`DATA_VARIANT=avg`) |
| Optimizer | Adam, learning rate 9.6 × 10⁻⁴ (constant), batch size 16, 20 epochs |
| Noise parameters | Learning rate × 10 (`NOISE_LR_MULT=10`), state-dependent amplitude maps (`NOISE_AMP_MAP=true`) |
| Weight averaging (EMA) | Decay 0.997 (FOSI), 0.9995 (MESACLIP) |
| Loss | Energy score, β = 0.8, on 10 × 10-cell tiles (`ENERGY_PATCH_SIZE=10`); ocean cells within 5 cells of land weighted × 2 |
| Ensemble | K = 20 members at evaluation |
| Output | Zero where the bilinear coarse SIT is zero (`COARSE_ZERO=true`); SIT clipped at 6 m (inputs and targets) |

### 1. Preprocessing

```bash
cd processing
qsub submit_build_X_Y_from_FOSI-HR_daily.sh      # FOSI X/Y pairs -> $DATA_ROOT/downscaling/training_data/
qsub submit_build_X_Y_from_MESA-HR_daily.sh      # MESACLIP 1: historical, d651007 (9 members, 1920-2005)
qsub submit_build_X_Y_from_MESA-HR_daily_rcp85.sh   # MESACLIP 2: RCP8.5, d651009 (6 members, 2006-2025); after step 1
qsub submit_stitch_MESA_HR_daily.sh                 # MESACLIP 3: join; after step 2
cd ..
```

The MESACLIP training files are built in three steps because the simulation is split across two GDEX datasets. Only six
members (.004, .005, .006, .007, .008, .010) have daily sea ice and daily 10 m wind in the RCP8.5 archive, so the join keeps
those six throughout, starts on 1 January 1999, and drops the two incomplete days at the 2006 boundary (see the docstring
of `stitch_MESA_HR_daily_hist_rcp85.py`). Step 2 reuses the regridding weights written by step 1.

The PIOMAS testbed inputs (2010–2023, CDR v6 concentration, JRA55-do winds):

```bash
qsub -v PRODUCTS="piomas_daily cdr_v6 is2_alongtrack_full" observations/download/submit_download.sh   # needs ~/.netrc for Earthdata
python processing/convert_PIOMAS_hiday_raw.py $(seq 2010 2023)        # PIOMAS v2.1 binary -> netCDF
python observations/processing/convert_cdr_v6_to_noleap.py             # CDR v6 -> one noleap file
qsub observations/inference/submit_build_X_Y_PIOMAS_obs_2010-2023.sh   # per-year X/Y, then the 2017-2022 join
```

### 2. Training

`training/submit_final2_training.sh` submits the final EngressNet, the deterministic U-Net and the nine extra seeds of the
seed ensemble, for one or both datasets. Without `--submit` it only prints the `qsub` commands.

```bash
bash training/submit_final2_training.sh both --submit
```

The two EngressNet runs it submits (run from `training/`):

```bash
cd training
# FOSI
qsub -N F2eng_F -l walltime=04:00:00 -v DATA_VARIANT=avg,TRAIN_YEARS=2000-2020,TEST_YEARS=2021,TRAIN_RANDOM_DAYS=1825,RANDOM_DAYS_SEED=0,BETA=0.8,COARSE_ZERO=true,NOISE_AMP_MAP=true,ENERGY_PATCH_SIZE=10,NOISE_LR_MULT=10,K=20,K_EVAL=20,EMA_DECAY=0.997,SEED=0,BATCH_NAME=FINAL2_FOSI_random1825 submit_engressnet_daily.sh
# MESACLIP
qsub -N F2eng_M -l walltime=10:00:00 -v DATA_VARIANT=avg,TRAIN_YEARS=2000-2020,TEST_YEARS=2021,TRAIN_RANDOM_DAYS=1825,RANDOM_DAYS_SEED=0,BETA=0.8,COARSE_ZERO=true,NOISE_AMP_MAP=true,ENERGY_PATCH_SIZE=10,NOISE_LR_MULT=10,K=20,K_EVAL=20,EMA_DECAY=0.9995,SEED=0,BATCH_NAME=FINAL2_MESA_random1825 submit_engressnet_daily_mesa.sh
cd ..
```

Learning rate (9.6 × 10⁻⁴), batch size (16), epochs (20) and the coastal weighting (5 cells, × 2) are the defaults of
`train_engressnet.py` and the templates. Outputs go to `results/FINAL2_<FOSI|MESA>_*`. Appendix sensitivity runs:
`bash training/submit_sensitivity_final2.sh both phase1 --submit`. Appendix A4 runs (MESACLIP trained on 2000–2010, tested on
2015–2021): `bash training/submit_extrapolation_a4.sh --submit`.

### 3. Evaluation

```bash
qsub -v DS=FOSI evaluation/revisions/submit_final2_eval_chain.sh   # truth restore, per-run tables, ocean metrics
qsub -v DS=MESA evaluation/revisions/submit_final2_eval_chain.sh
qsub evaluation/revisions/submit_final2_metrics.sh                 # probabilistic metrics, IIEE, community values
python evaluation/revisions/accuracy_metrics.py                    # Figs. 5 and A3
python evaluation/revisions/brier_scores.py                        # Fig. 9 (run after the testbed below: panel c)
qsub evaluation/revisions/submit_sensitivity_final2_eval.sh        # Figs. A1-A2 (after the sensitivity runs)
python figures/build_piomas_fosi_mesa_seasonal_cycle.py            # Fig. 11 input
```

Reanalysis testbed (Table 3, Figs. 9c and 12), after the FOSI training runs:

```bash
qsub observations/processing/submit_is2_cells.sh                     # ICESat-2 pass-cells and 10 km bins (needs the FOSI run's land mask)
python observations/inference/submit_final2_obs_inference.py --submit   # PIOMAS 2018-2022 and 2010-2023 runs, then pass-cell sampling
python observations/inference/submit_seedens_obs_inference.py --submit  # det-MSE seed ensemble on PIOMAS, then sampling
qsub observations/processing/submit_cice_ceiling.sh                  # CICE truth at the pass-cells (sub-grid variability bars)
qsub evaluation/revisions/submit_trim_piomas_to_is2_window.sh        # optional: trims the 2018-2022 output to the ICESat-2 period
python evaluation/revisions/is2_crps_basis.py                         # Table 3 CRPS
python evaluation/revisions/is2_seed_ensemble.py                      # Table 3 seed-ensemble rows
python evaluation/revisions/is2_spread_error.py                       # Table 3 spread/error
python evaluation/revisions/part3_is2_bias_r.py                       # ICESat-2 bias and correlation (text)
```

Without `--submit` the two drivers only print their `qsub` commands. The inference runs go to
`results/PIOMAS_2018-2022_FINAL2_FOSI{,_detmse,_detmse_seedens}` and `results/PIOMAS_2010-2023_cdrv6_FINAL2_FOSI`.

### 4. Figures

```bash
qsub figures/figures_v2/submit_make_v2_figures.sh    # figure data, then every figure below except Figs. 1 and 4
python figures/build_engressnet_schematic.py          # Fig. 4 (no data needed)
```

`make_v2_figures.py` writes to `figures/figures_v2/` (supplementary figures to `figures/figures_v2/supplementary/`).
It can also be run cell by cell, in VS Code or as `make_figures.ipynb` (`python make_v2_figures.py --write-notebook`).

### Figures and tables

All figures except Figs. 1 and 4 are drawn by `figures/figures_v2/make_v2_figures.py`. The script column names the step
that computes the data each one draws.

| Paper item | Content | Script |
|---|---|---|
| Fig. 1 | Framework schematic | Drawn by hand (not in this repository) |
| Fig. 2 | Study domain | `make_v2_figures.py` |
| Fig. 3 | Coarse and fine SIT example | `make_v2_figures.py` |
| Fig. 4 | EngressNet architecture | `figures/build_engressnet_schematic.py` |
| Fig. 5 | Accuracy metrics | `evaluation/revisions/accuracy_metrics.py` |
| Fig. 6 | Example fields, 31 Jan 2021 | `make_v2_figures.py` (saved model outputs) |
| Fig. 7 | Probabilistic metrics | `evaluation/revisions/spatial_prob_metrics.py` (via `submit_final2_metrics.sh`) |
| Fig. 8 | Rank histogram and spread–skill | `figures/figures_v2/build_figure_data.py`, `evaluation/revisions/sit_type_metrics.py` |
| Fig. 9 | Reliability | `evaluation/revisions/brier_scores.py` |
| Fig. 10 | Community SIT | `evaluation/revisions/community_table4.py` |
| Fig. 11 | Seasonal cycle (PIOMAS, FOSI, MESACLIP) | `figures/build_piomas_fosi_mesa_seasonal_cycle.py`, `build_figure_data.py` |
| Fig. 12 | Downscaled PIOMAS vs ICESat-2, 2021 | `observations/inference/submit_final2_obs_inference.py`, `observations/processing/build_is2_cells.py`, `extract_alongtrack_ensemble.py` |
| Table 1 | Predictor and target variables | Descriptive (data built by `processing/`) |
| Table 2 | Evaluation metrics | Descriptive (computed in `evaluation/revisions/`) |
| Table 3 | ICESat-2 testbed scores | `evaluation/revisions/is2_crps_basis.py`, `is2_seed_ensemble.py`, `is2_spread_error.py`; sub-grid variability in `make_v2_figures.py` |
| Fig. A1, A2 | Sensitivity tests (MESACLIP, FOSI) | `training/submit_sensitivity_final2.sh`, `evaluation/revisions/sensitivity_final2_metrics.py` |
| Fig. A3 | Accuracy with the seed ensemble | `evaluation/revisions/accuracy_metrics.py` |
| Appendix A4 | Extrapolation beyond the training period | `training/submit_extrapolation_a4.sh`, then `evaluation/restore_raw_truth.py` on both batches and `evaluation/revisions/summarize_rev_runs.py` (`submit_summarize_rev_runs.sh`) |
| Supplement: domain-mean, pattern-correlation, community, temporal-correlation, bias/std, bias time series, anomaly correlation, Taylor, power spectra | | `build_figure_data.py` |
| Supplement: power spectra on single dates | | `evaluation/revisions/psd_dates.py` |
| Supplement: member power spectra | | `make_v2_figures.py` (saved model outputs) |
| Supplement: CRPS by SIT type | | `evaluation/revisions/sit_type_metrics.py` |
| Supplement: sub-grid variability at ICESat-2, ICESat-2 binned comparison | | `observations/processing/extract_cice_at_is2.py`, `extract_alongtrack_ensemble.py`; `make_v2_figures.py` (`subgrid_values`) |
| Supplement: simulated seasonal cycle | | `build_figure_data.py` |

Numbers quoted in the text come from `evaluation/revisions/part3_perfect_model_stats.py` (perfect model),
`part3_is2_bias_r.py` (ICESat-2 bias), `time_inference_final2.py` (computational cost) and `iiee_check.py`.

## License

MIT; see `LICENSE`.
