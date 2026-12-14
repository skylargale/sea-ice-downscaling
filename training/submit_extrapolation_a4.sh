#!/bin/bash
# Appendix A4 (extrapolation beyond the training period): MESACLIP EngressNet trained on 2000-2010 (all six members, every day),
# tested on 2021, then the same checkpoint run inference-only on each of 2015-2020 (afterok on the training job).
# Run it directly from anywhere (not with qsub); without --submit it only prints the qsub commands.
#
#   ./submit_extrapolation_a4.sh [--submit]
#
# Settings are the final configuration (avg input, K = 20, beta = 0.8, 10 x 10 energy tiles, amplitude maps, noise lr x 10,
# EMA 0.9995, coarse-zero rule, default lr / batch size / epochs / coastal weighting), except for the contiguous training years.
# Outputs: results/REV_G_MESA_extrap (training run, test 2021) and results/REV_G_MESA_extrap_eval (one run per test year).
# Afterwards, from the repo root:
#   python evaluation/restore_raw_truth.py results/REV_G_MESA_extrap results/REV_G_MESA_extrap_eval
#   qsub evaluation/revisions/submit_summarize_rev_runs.sh        # -> rev_G_summary.csv (Appendix A4 numbers)
set -euo pipefail
cd "$(dirname "$0")"
source ../paths.sh   # PROJECT_ROOT: the templates write to $PROJECT_ROOT/results
SUBMIT="${1:-}"
T=submit_engressnet_daily_mesa.sh
ENG="DATA_VARIANT=avg,NOISE_AMP_MAP=true,ENERGY_PATCH_SIZE=10,NOISE_LR_MULT=10,K=20,K_EVAL=20,BETA=0.8,COARSE_ZERO=true"

# training: 11 years x 6 members (about twice the samples of the final model), so a longer walltime
TRAIN_CMD=(qsub -N Gext_train -l walltime=16:00:00 -v "$ENG,EMA_DECAY=0.9995,SEED=0,TRAIN_YEARS=2000-2010,TEST_YEARS=2021,BATCH_NAME=REV_G_MESA_extrap" $T)
echo "${TRAIN_CMD[*]}"
if [ "$SUBMIT" = --submit ]; then
    JID=$("${TRAIN_CMD[@]}"); echo "  -> $JID"
    CK="$PROJECT_ROOT/results/REV_G_MESA_extrap/Gext_train_2000-2010_2021_${JID}/model_state_dict.pt"
else
    JID="<train_jobid>"; CK="results/REV_G_MESA_extrap/Gext_train_2000-2010_2021_<train_jobid>/model_state_dict.pt"
fi

# inference only on 2015-2020 (normalization from the same 2000-2010 training years)
for y in 2015 2016 2017 2018 2019 2020; do
    cmd=(qsub -N "Gext_$y" -W "depend=afterok:$JID" -l walltime=02:00:00
         -v "$ENG,SEED=0,TRAIN_YEARS=2000-2010,TEST_YEARS=$y,NUM_EPOCHS=0,INIT_CHECKPOINT=$CK,BATCH_NAME=REV_G_MESA_extrap_eval" $T)
    echo "${cmd[*]}"
    if [ "$SUBMIT" = --submit ]; then "${cmd[@]}"; fi
done
