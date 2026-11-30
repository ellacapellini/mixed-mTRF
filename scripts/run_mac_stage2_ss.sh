#!/bin/bash
# Stage 2 recovery grid on the fast patient-level ("-ss") models. Resumable; run in chunks:  caffeinate -i bash scripts/run_mac_stage2_ss.sh
set -u
cd "$(dirname "$0")/.."
C="--stage2-cpus 2 --cpus 6 --nice 10 --cooldown-s 60 --max-hours 3"
M="A-pop-ss,B-pop-amp-ss,B-pop-hyp-ss"
ARGS="--n_patients 8 --n_electrodes 16 --n_times 24000 --draws 500 --tune 500 --chains 2 --cores 2"
# 1) recovery grid: simulated mechanism x SNR x seed x model
for snr in 0.03 0.1; do
  python run_local.py --only ladder --tag _ss_snr$snr --models $M --modes null,gain,latency,width --seeds 0-9 --stage2-args "$ARGS --snr $snr" $C
done
# 2) does B-pop-hyp-ss recover known patient differences in smoothness? (patients differ in true width)
python run_local.py --only smoothness --tag _ss --smooth-models B-pop-amp-ss,B-pop-hyp-ss --smooth-args "--n_patients 8 --n_electrodes 16 --snr 0.1 --draws 500 --tune 500 --chains 2 --cores 2" $C
# 3) learning evolution: more data / more patients
python run_local.py --only learning --tag _ss --models $M --modes gain --seeds 0-4 --n-times-list 6000,12000,24000,48000 --fit-patients-list 2,4,6,8 \
  --stage2-args "--n_patients 8 --n_electrodes 16 --snr 0.1 --draws 500 --tune 500 --chains 2 --cores 2" $C
echo "done. Now: bash scripts/make_figures.sh"
