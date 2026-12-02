#!/bin/bash
# ERP CORE, FIRST 40 subjects (sub-001 .. sub-040) of each task, default paths data/erpcore/P3 and data/erpcore/N400.
#   (a) the real-data analysis through the seven models (effect curve vs epoch average, paired gain over the mTRF, learning on 10 FIXED unseen
#       subjects, R-hat), and
#   (b) the ERP-CORE-CALIBRATED 7 x 7 recovery matrix: every model fitted to the real subjects is used as a generator (real design, real SNR),
#       all seven are refitted to the simulated data  ->  Pearson | R-hat | shape, green/red recovery matrix, same-shape overlay.
# (b) is the slow part (about 3 repetitions x 7 generators x 7 fits per task): run it overnight.
#   caffeinate -i bash scripts/run_mac_erpcore7.sh          (P3=/other/path N400=/other/path to override;  REPS=2 for a faster (b);  SKIP_REC=1 to skip (b))
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
P3=${P3:-data/erpcore/P3}; N400=${N400:-data/erpcore/N400}; REPS=${REPS:-3}
# NUTS inside the calibrated grid costs ~1 h per C2 fit per dataset (about 2 days per task): default OFF.  R-hat is reported from the real-data fit (above) and from the synthetic grid.
# NUTS_REC=1 turns it on for the BM-C2 generator only (about 7 h per task):  NUTS_REC=1 bash scripts/run_mac_erpcore7.sh
REC_NUTS=""; [ "${NUTS_REC:-0}" = "1" ] && REC_NUTS="--nuts --nuts-reps 1 --nuts-gens BM-C2 --draws 300 --tune 300 --chains 4"
mkdir -p results/erpcore7 results/erpcore7rec
for T in P3 N400; do
  R=$P3; [ $T = N400 ] && R=$N400; t=$(echo $T | tr 'A-Z' 'a-z')
  python -m mixed_trf erpcore7 --root $R --task $T --max-subjects 40 --n-hold 10 --learn-k 5,10,15,20,30 --learn-reps 5 --starts 1 \
      --nuts --draws 500 --tune 500 --chains 4 --out results/erpcore7/${t}_40.jsonl
done
python -m mixed_trf plot-erpcore7 --glob 'results/erpcore7/*_40.jsonl' --out figures/erpcore7
if [ "${SKIP_REC:-0}" != "1" ]; then
  for T in P3 N400; do
    R=$P3; [ $T = N400 ] && R=$N400; t=$(echo $T | tr 'A-Z' 'a-z')
    python -m mixed_trf erpcore7rec --root $R --task $T --max-subjects 40 --reps $REPS --starts 1 \
        --skip-existing $REC_NUTS --out results/erpcore7rec/${t}_40.jsonl
  done
  python -m mixed_trf plot-erpcore7rec --glob 'results/erpcore7rec/*_40.jsonl' --out figures/erpcore7rec
fi
echo "done: figures/erpcore7 and figures/erpcore7rec/{P3,N400}"
