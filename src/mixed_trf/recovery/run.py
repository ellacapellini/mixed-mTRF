"""One cell of the 7 x 7 matrix: simulate from ONE generator, fit all (or some) of the seven fitters, score on held-out time.

    python -m mixed_trf recovery --gen BM-C2 --seed 3 --snr 0.1 --out results/recovery/x.jsonl

Row: per fitter held-out log-lik per sample (+ per-patient values), marginal likelihood, hyperparameters, fitted population
surface h(tau | z) at z = -1, 0, 1, 2 next to the TRUE surface (for the shape overlay), and the winners under two rules:
 argmax, and the parsimony rule "simplest model within 1 SE of the best" (SE from per-patient paired differences).
--n_times / --fit_patients / --frac_train give the learning-evolution axes.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .fitters import FITTERS, fit, heldout_ll, heldout_pearson, surface, surface_band
from .generators import GENERATORS, Z_GRID, simulate
from .stats import build_stats, make_knots

COMPLEXITY = {"mTRF": 0, "M0": 0.5, "A-C1": 1, "A-C2": 2, "BM-C1": 3, "BSE-C1": 3, "BM-C2": 4, "BSE-C2": 4}
ZS = [-1.0, 0.0, 1.0, 2.0]


def winners(per):
    """per: {model: per-patient ll array}. -> (argmax winner, 1-SE parsimony winner)."""
    names = [m for m in per if m != "M0"]          # M0 is a diagnostic 8th fitter: it never takes part in the seven-model decision
    tot = {m: float(np.mean(per[m])) for m in names}
    best = max(names, key=tot.get)
    cand = []
    for m in names:
        d = np.asarray(per[best]) - np.asarray(per[m])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        if tot[best] - tot[m] <= se:
            cand.append(m)
    pars = min(cand, key=lambda m: (COMPLEXITY[m], -tot[m]))
    return best, pars


def run(a):
    t0 = time.time()
    n_sim = max(a.n_times, a.sim_max_times or 0)
    taus, H, pats = simulate(a.gen, a.seed, n_patients=a.n_patients, n_electrodes=a.n_electrodes, n_times=n_sim, snr=a.snr,
                               common_frac=a.common_frac, electrode_shift_sd=a.electrode_shift_sd, c2_strength=a.c2_strength, patient_scale=a.patient_scale, c2_mode=getattr(a, "c2_mode", "all"))
    knots = make_knots(pats, a.knots)
    pool = a.pool if a.pool != "auto" else ("mean" if a.common_frac > 0 else "sum")
    if n_sim > a.n_times:
        # PAIRED learning curves with a FIXED test set: the recording is always the full n_sim samples, the test block is its last 25 % in every job, and
        # "recording length n_times" only limits how much of the training block (the first 75 %) is used.  Only the first two patients, who are in
        # every fit, are scored, so the held-out data do not change with the number of fitted patients either.
        st = build_stats(pats, len(taus), knots, n_sim, n_patients=a.fit_patients, frac_train=a.frac_train * a.n_times / n_sim, pool=pool)
        st["eval_patients"] = min(2, len(st["n_te"]))
    else:
        st = build_stats(pats, len(taus), knots, a.n_times, n_patients=a.fit_patients, frac_train=a.frac_train, pool=pool)
    models = a.models.split(",") if a.models else FITTERS
    row = {"gen": a.gen, "seed": a.seed, "snr": a.snr, "n_patients": a.n_patients, "fit_patients": a.fit_patients or a.n_patients,
           "n_electrodes": a.n_electrodes, "common_frac": a.common_frac, "pool": pool, "electrode_shift_sd": a.electrode_shift_sd, "c2_strength": a.c2_strength, "c2_mode": getattr(a, "c2_mode", "all"), "patient_scale": a.patient_scale, "sim_max_times": a.sim_max_times, "n_times": a.n_times, "frac_train": a.frac_train, "knots": a.knots, "fitters": {}}
    zi = [int(np.argmin(np.abs(Z_GRID - z))) for z in ZS]
    row["truth"] = {"taus": taus.tolist(), "z": ZS, "h": [H[i].tolist() for i in zi]}
    row["noise_free_patients"] = [int(len(p["onsets"])) for p in pats]
    per = {}
    for m in models:
        nuts = {"draws": a.draws, "tune": a.tune, "chains": a.chains, "cores": a.chains} if a.nuts else None
        r = fit(m, st, taus, knots, n_starts=a.starts, seed=a.seed, maxiter=a.maxiter, nuts=nuts)
        ll, pp = heldout_ll(r, st)
        pr, prp = heldout_pearson(r, st)
        per[m] = pp
        h = surface(r, taus, knots, ZS); lo, hi = surface_band(r, taus, knots, ZS)
        # patient-level fitted curves at z = 0 and z = +1 (for the model-structure figure)
        hp = [[(r["theta"][q][:len(taus)] + z * r["theta"][q][len(taus):2 * len(taus)]).tolist() for q in range(r["theta"].shape[0])] for z in (0.0, 1.0)]
        row["fitters"][m] = {"heldout_ll": ll, "per_patient_ll": pp, "pearson": pr, "per_patient_pearson": prp, "logml": r["logml"],
                             "elapsed_s": r["elapsed"], "hyp": r["hyp"], "h": h.tolist(), "h_lo": lo.tolist(), "h_hi": hi.tolist(),
                             "h_patients_z0_z1": hp, "noise_sd": r["s"].tolist(), "nuts": r["nuts"], "opt": r["opt"]}
        print(f"  {a.gen} <- {m}: heldout ll {ll:.5f} ({r['elapsed']:.0f}s)", flush=True)
    row["winner_argmax"], row["winner_parsimony"] = winners(per)
    row["elapsed_s"] = time.time() - t0
    line = json.dumps(row)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "a") as f:
            f.write(line + "\n")
    print(f"{a.gen} seed {a.seed}: argmax -> {row['winner_argmax']}, parsimony -> {row['winner_parsimony']}")
    return row


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", required=True, choices=GENERATORS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snr", type=float, default=0.1)
    ap.add_argument("--n_patients", type=int, default=8)
    ap.add_argument("--n_electrodes", type=int, default=4)
    ap.add_argument("--n_times", type=int, default=24000)
    ap.add_argument("--common_frac", type=float, default=0.0, help="share of noise variance common to all electrodes of a patient (use ~0.5 with many electrodes)")
    ap.add_argument("--electrode_shift_sd", type=float, default=0.0, help="per-electrode latency offset sd in ms (use ~10 with many electrodes)")
    ap.add_argument("--fit_patients", type=int, default=None)
    ap.add_argument("--frac_train", type=float, default=1.0)
    ap.add_argument("--patient_scale", type=float, default=1.0, help="0 = all patients share gain and latency (the group mTRF is then the true model)")
    ap.add_argument("--pool", choices=["auto", "sum", "mean"], default="auto", help="electrodes: sum (independent noise) or mean channel (shared noise); auto = mean if common_frac > 0")
    ap.add_argument("--c2_mode", choices=("all", "size"), default="all", help="all: strength scales size, lag shrinkage and amplitude growth; size: only the size")
    ap.add_argument("--c2_strength", type=float, default=1.0, help="scales the surprisal-by-shape interaction of the C2 generators (delta, gamma, sd)")
    ap.add_argument("--sim_max_times", type=int, default=None, help="simulate this many samples and use a prefix of n_times: paired recording-length axis")
    ap.add_argument("--knots", type=int, default=5)
    ap.add_argument("--models", default="")
    ap.add_argument("--starts", type=int, default=2)
    ap.add_argument("--maxiter", type=int, default=150)
    ap.add_argument("--nuts", action="store_true", help="also run NUTS on the hyperparameters -> max R-hat / min ESS / divergences (slow for B-C2)")
    ap.add_argument("--draws", type=int, default=300); ap.add_argument("--tune", type=int, default=300); ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--out", default=None)
    return ap


def main(argv=None):
    return run(build_parser().parse_args(argv))
