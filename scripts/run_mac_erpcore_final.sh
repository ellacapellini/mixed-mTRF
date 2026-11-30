#!/bin/bash
# ERP CORE final: group fit + learning evolution (refit on k = 5,10,20,40 subjects). Edit the two roots to your folders.
#   caffeinate -i bash scripts/run_mac_erpcore_final.sh
set -u
cd "$(dirname "$0")/.."
P3=${P3:-data/erpcore/P3}; N400=${N400:-data/erpcore/N400}
for sd1 in 0.1 0.3; do
  python -m mixed_trf erpcore --root $P3   --task P3   --bayes A-pop-ss,B-pop-amp-ss,B-pop-hyp-ss --sd1 $sd1 --learn-k 5,10,20,40 --out results/erpcore/p3_final_sd$sd1.jsonl
  python -m mixed_trf erpcore --root $N400 --task N400 --bayes A-pop-ss,B-pop-amp-ss,B-pop-hyp-ss --sd1 $sd1 --learn-k 5,10,20,40 --out results/erpcore/n400_final_sd$sd1.jsonl
done