#!/bin/bash
# Stage 1 GRID: effect size x SNR (fills the power map beyond SNR 0.03). Resumable; chunked for the Mac.
#   caffeinate -i bash scripts/run_mac_grid.sh
set -u
cd "$(dirname "$0")/.."
C="--cpus 3 --nice 10 --cooldown-s 60 --max-hours 2"
for s in 1 2 3; do
  python run_local.py --only ieeg1 --tag _grid_es$s --seeds 400-429 --bands lfp,hg --snrs 0.01,0.1 --ieeg-args "--estimator binned --effect_scale $s" $C
done
# SNR 0.03 / es 0.5 / es 1 already exist (stage1_main, es0.5). Rhythm SNR 0.1 for the gain-offset diagnosis:
python run_local.py --only ieeg1 --tag _rhy_grid --seeds 300-319 --bands lfp --snrs 0.1 --ieeg-args "--estimator binned --rhythm isochronous --violation_p 0.1" $C
echo "Grid finished. Now: bash scripts/make_figures.sh"