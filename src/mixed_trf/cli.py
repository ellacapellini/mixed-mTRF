"""Command line:  python -m mixed_trf <command> [args]

  models                    list the models of the ladder
  selftest                  likelihood identity + tiny end-to-end Bayesian fit
  stage1  [...]             iEEG-like simulation + fast ridge/binned estimator (ieeg_stage1 arguments)
  testbed [...]             single-electrode-family ERP testbed (erp_testbed arguments)
  erpcore --task P3|N400 ... ERP CORE positive control (BIDS raw -> per-subject TRF -> group interval)
  erpcore7 --task T ...     ERP CORE through the same 7 models (+ plot-erpcore7)
  erpcore7rec --task T ...  ERP-CORE-calibrated 7x7 recovery (+ plot-erpcore7rec)
  recovery --gen G [...]    ONE cell of the 7x7 model-recovery matrix (all 7 fitters on data from generator G)
  plot-recovery [...]       7x7 matrix, same-shape overlay, learning evolution
  stage2  --model M [...]   fit ONE Bayesian model on simulated data (one model at a time)
  summarize [...]           gates/verdict table over stage-1 jsonl results
  plot-stage1 [...]         Stage-1 figures (recovery, bias, detection, coverage, selection, power map)
  plot-stage2 [...]         Stage-2 figures (TRF recovery, ladder, diagnostics, held-out, smoothness)
  plot-learning [...]       learning-evolution figures from stage-2 jsonl results
"""
from __future__ import annotations

import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__); return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "models":
        from .models.registry import MODELS
        for k, v in MODELS.items():
            print(f"{k:14s} {v}")
    elif cmd == "selftest":
        from .models.pop_trf import _selftest; _selftest()
    elif cmd == "stage1":
        from .stage1.pipeline import main as m; m(rest)
    elif cmd == "testbed":
        from .simulation.testbed import main as m; m(rest)
    elif cmd == "erpcore":
        from .experiments.erpcore import main as m; m(rest)
    elif cmd == "erpcore7":
        from .recovery.erpcore7 import main as m; m(rest)
    elif cmd == "plot-erpcore7":
        from .recovery.erpcore7 import plot as m; m(rest)
    elif cmd == "erpcore7rec":
        from .recovery.erpcore7_rec import main as m; m(rest)
    elif cmd == "plot-erpcore7rec":
        from .recovery.erpcore7_rec import plot as m; m(rest)
    elif cmd == "recovery":
        from .recovery.run import main as m; m(rest)
    elif cmd == "plot-recovery":
        from .recovery.figures import main as m; m(rest)
    elif cmd == "stage2":
        from .experiments.stage2 import main as m; m(rest)
    elif cmd == "summarize":
        import runpy
        sys.argv = ["summarize"] + rest
        runpy.run_module("mixed_trf.evaluation.summarize", run_name="__main__")
    elif cmd == "plot-stage1":
        from .evaluation.figures import main_stage1 as m; m(rest)
    elif cmd == "plot-stage2":
        from .evaluation.figures import main_stage2 as m; m(rest)
    elif cmd == "plot-learning":
        from .evaluation.learning import main as m; m(rest)
    else:
        print(f"unknown command {cmd!r}\n{__doc__}"); return 2
    return 0
