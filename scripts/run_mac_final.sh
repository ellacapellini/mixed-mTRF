#!/bin/bash
# FINAL RUN: all SEVEN models on the same simulated data (paired), + learning evolution for all seven. Resumable; rerun until "pending 0".
#   caffeinate -i bash scripts/run_mac_final.sh
# The three -ss models and their grids already exist (run_mac_stage2_ss.sh); only the four electrode-level models are new.
set -u
cd "$(dirname "$0")/.."
C="--stage2-cpus 2 --cpus 6 --nice 10 --cooldown-s 60 --max-hours 3"
ARGS="--n_patients 8 --n_electrodes 16 --n_times 24000 --draws 500 --tune 500 --chains 2 --cores 2"
FAST="A-pop,A-pop-10,B-pop-amp"
# 1) recovery grid, identical settings/seeds/tags as the -ss runs so the comparison is paired
for snr in 0.03 0.1; do
  python run_local.py --only ladder --tag _ss_snr$snr --models $FAST --modes null,gain,latency,width --seeds 0-9 --stage2-args "$ARGS --snr $snr" $C
done
# 2) learning evolution for the fast four electrode-level + ss models (same tag as the ss learning runs)
python run_local.py --only learning --tag _ss --models $FAST --modes gain --seeds 0-4 --n-times-list 6000,12000,24000,48000 --fit-patients-list 2,4,6,8 \
  --stage2-args "--n_patients 8 --n_electrodes 16 --snr 0.1 --draws 500 --tune 500 --chains 2 --cores 2" $C
# 3) B-pop-hyp (electrode-level GP hyperparameters): slow and was sampler-pathological. LAST, seeds 0-4 first, SNR 0.1 only.
python run_local.py --only ladder --tag _ss_snr0.1 --models B-pop-hyp --modes null,gain,latency,width --seeds 0-4 --stage2-args "$ARGS --snr 0.1" --stage2-cpus 2 --cpus 6 --nice 10 --cooldown-s 60 --max-hours 4
echo "done (rerun until all pending = 0). Then: bash scripts/make_figures.sh"