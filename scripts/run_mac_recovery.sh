#!/bin/bash
# FINAL RUN v3.  EVERYTHING AT 8 patients x 128 electrodes (per-electrode latency spread 10 ms, half of the noise shared across a patient's electrodes,
# fitted on the electrode-MEAN channel; the cost does not depend on the electrode count).  All eight fitters (the seven + the M0 diagnostic).
# Fixed since v2: the parsimony rule crashed with KeyError 'M0' whenever M0 tied with the best model (all mTRF-generator jobs and some SNR 0.003 jobs).
# Those jobs wrote nothing, so just rerun: finished jobs are skipped.      caffeinate -i bash scripts/run_mac_recovery.sh
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
C="--stage2-cpus 2 --cpus 6 --nice 10 --cooldown-s 30 --max-hours 3"
ALL="mTRF,A-C1,A-C2,BM-C1,BM-C2,BSE-C1,BSE-C2,M0"
E128="--n_electrodes 128 --common_frac 0.5 --electrode_shift_sd 10"
# 1) MAIN 7 x 7 matrix, SNR 0.1, 10 seeds per generator (70 jobs; the finished ones are skipped, the failed mTRF-generator ones rerun)
python run_local.py --only recovery --tag _e128m --rec-snrs 0.1 --seeds 0-9 --rec-args "$E128 --models $ALL" $C
# 2) stronger, clearly non-linear C2 (c2_strength 3): can C2 be told from C1 at all?  (35 jobs)
python run_local.py --only recovery --tag _e128c2x3 --rec-snrs 0.1 --seeds 0-4 --rec-args "$E128 --c2_strength 3 --models $ALL" $C
# 3) SNR axis: where does recovery start to fail?  (SNR is per electrode; 105 jobs)
python run_local.py --only recovery --tag _e128snr --rec-snrs 0.03,0.01,0.003 --seeds 0-4 --rec-args "$E128 --models $ALL" $C
# 4) learning evolution, PAIRED with a FIXED test block (v9: the test block and the scored patients no longer change with the training size).
#    FIRST move the old pair results away:   mkdir -p results/recovery_old && mv results/recovery/reclearn_e128pair_* results/recovery_old/
#     (generators mTRF, A-C1, BM-C2; 5 seeds): more data (all patients) ... and more patients (24000 samples)
python run_local.py --only reclearn --tag _e128pair --rec-gens mTRF,A-C1,BM-C2 --rec-snrs 0.1 --seeds 0-4 --n-times-list 6000,12000,24000,48000 --fit-patients-list 8 --rec-args "$E128 --starts 1 --sim_max_times 48000" $C
python run_local.py --only reclearn --tag _e128pair --rec-gens mTRF,A-C1,BM-C2 --rec-snrs 0.1 --seeds 0-4 --n-times-list 24000 --fit-patients-list 2,4,6 --rec-args "$E128 --starts 1 --sim_max_times 48000" $C
# 5) max R-hat (NUTS, 4 chains x 500 + 500, every generator, seed 0, all six non-mTRF fitters).  Slow (B-C2 cells): run LAST / overnight.
#    The v2 check (BM-C2 data, 4 x 800) gave R-hat 1.000-1.003 for A-C2, BM-C1, BM-C2: the >1.01 of the very first run was the short 2 x 200 chains.
python run_local.py --only recovery --tag _e128nuts --rec-snrs 0.1 --seeds 0 --rec-args "$E128 --nuts --draws 500 --tune 500 --chains 4 --starts 1 --models A-C1,A-C2,BM-C1,BM-C2,BSE-C1,BSE-C2" --stage2-cpus 4 --cpus 6 --nice 10 --cooldown-s 30 --max-hours 12
# 7) sanity check for the mTRF row: data from the mTRF generator with IDENTICAL patients (patient_scale 0). If the group mTRF cannot win even here, something is wrong; if it wins here, it lost above only because the patients differ.
python run_local.py --only recovery --tag _e128homog --rec-gens mTRF --rec-snrs 0.1 --seeds 0-9 --rec-args "$E128 --patient_scale 0 --models mTRF,A-C1,A-C2,BM-C1,BM-C2,BSE-C1,BSE-C2" $C
echo "done (rerun until pending 0). Figures (E = 128 throughout):"
echo "  python -m mixed_trf plot-recovery --glob 'results/recovery/*.jsonl' --electrodes 128 --out figures/recovery_e128"
echo "  python -m mixed_trf plot-recovery --glob 'results/recovery/*.jsonl' --electrodes 128 --c2_strength 3 --out figures/recovery_e128_c2x3"
# 6) R-hat for the mTRF fitter (its single ridge-sd hyperparameter), same seed-0 datasets; takes minutes
python run_local.py --only recovery --tag _e128nutsm --rec-snrs 0.1 --seeds 0 --rec-args "$E128 --nuts --draws 500 --tune 500 --chains 4 --starts 1 --models mTRF" --stage2-cpus 4 --cpus 6 --nice 10 --cooldown-s 30 --max-hours 3
