"""ERP-CORE-CALIBRATED 7 x 7 recovery matrix.

Real EEG has no ground truth, so a generator x fitter matrix cannot be read off it directly.  What CAN be done is a parametric bootstrap:

  1. fit each of the seven models to the REAL subjects of one ERP CORE task (P3 or N400);
  2. use each fitted model as a GENERATOR: its own patient-level coefficients theta_p, its own noise level s_p, and the REAL stimulus
     sequences, z-values, epoch timing and train/test split of every subject (so the design, the number of subjects, the recording length and
     the signal-to-noise ratio are those of ERP CORE, not invented);
  3. simulate R fresh noise realisations per generator, fit all seven models to each, score on the held-out last 25 %.

The matrix therefore answers the question that matters for the real analysis: "with THIS many subjects, THIS design and THIS SNR, could the
seven models be told apart, and does the shape of the effect come back?"  The rows are written in the schema of recovery/run.py, so the
figures are the ones of the synthetic study (python -m mixed_trf plot-erpcore7rec).

    python -m mixed_trf erpcore7rec --root data/erpcore/P3 --task P3 --max-subjects 40 --reps 4 --out results/erpcore7rec/p3.jsonl

Limitations (stated in the figure captions): the generator coefficients are the fitted POSTERIOR MEANS (shrunk, hence slightly smoother and less
variable across subjects than the real ones); the modulator is binary (two knots), so C1 and C2 describe the same function and differ only in prior.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from .erpcore7 import L, TAUS, subject_blocks, dense_stats
from .fitters import FITTERS, fit, heldout_ll, heldout_pearson, surface, surface_band
from .run import winners
from ..data.erpcore import load_subject


def _sim_stats(X, ys, split=0.75):
    """A_tr, A_te once (they do not depend on y), b / y'y for every simulated y (columns of ys)."""
    n = X.shape[0]; ntr = int(n * split)
    m = X[:ntr].mean(0); Xc = X - m
    A_tr = Xc[:ntr].T @ Xc[:ntr]; A_te = Xc[ntr:].T @ Xc[ntr:]
    Y = ys - ys[:ntr].mean(0)
    b_tr = Xc[:ntr].T @ Y[:ntr]; b_te = Xc[ntr:].T @ Y[ntr:]
    return A_tr, A_te, b_tr.T, b_te.T, (Y[:ntr] ** 2).sum(0), (Y[ntr:] ** 2).sum(0), ntr, n - ntr, Xc


def run(a):
    root = a.root
    if not glob.glob(os.path.join(root, "sub-*")):
        inner = [x for x in sorted(glob.glob(os.path.join(root, "*"))) if glob.glob(os.path.join(x, "sub-*"))]
        root = inner[0] if inner else root
    subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "sub-*")))
    if a.max_subjects:
        subs = subs[:a.max_subjects]
    models = a.models.split(",") if a.models else FITTERS
    t0 = time.time()

    # ---- pass 1: real data -> real sufficient statistics (one dense design alive at a time); keep the small raw series for pass 2
    raw, parts, knots = [], [], None
    for sid in subs:
        d = load_subject(root, sid, a.task, fs=100.0)
        if knots is None:
            knots = np.unique(np.round(d["z"], 3))
            if len(knots) != 2:
                raise SystemExit(f"expected a binary modulator, found {len(knots)} levels")
        parts.append(dense_stats([subject_blocks(d, knots)]))
        raw.append({k: d[k] for k in ("y", "event", "z", "nuis")}); print("pass 1", sid, flush=True)
    st = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    P = len(subs); zlo, zhi = float(knots[0]), float(knots[-1]); ZS = [zlo, zlo, zhi, zhi]      # rows 0 / 3 = the two conditions (figure code reads h[3] - h[0])

    # ---- the seven generators = the seven models fitted to the real subjects
    gen = {}
    for g in models:
        r = fit(g, st, TAUS, knots, n_starts=a.starts, seed=0, maxiter=a.maxiter)
        gen[g] = {"theta": r["theta"], "s": r["s"], "h": surface(r, TAUS, knots, ZS)}
        print(f"  generator {g} fitted to the real {a.task} data ({r['elapsed']:.0f}s)", flush=True)

    # ---- pass 2: simulate.  columns of Y = (generator, repetition)
    cells = [(g, rep) for g in models for rep in range(a.reps)]
    rng = np.random.default_rng(a.seed)
    acc = {c: {k: [] for k in ("A_tr", "b_tr", "yty_tr", "n_tr", "A_te", "b_te", "yty_te", "n_te")} for c in cells}
    for p, d in enumerate(raw):
        X, _ = subject_blocks(d, knots)
        n = X.shape[0]; ntr = int(n * 0.75); Xc = X - X[:ntr].mean(0)
        Y = np.empty((n, len(cells)))
        for j, (g, rep) in enumerate(cells):
            Y[:, j] = Xc @ gen[g]["theta"][p] + gen[g]["s"][p] * rng.standard_normal(n)
        A_tr, A_te, b_tr, b_te, yy_tr, yy_te, n_tr, n_te, _ = _sim_stats(X, Y)
        for j, c in enumerate(cells):
            o = acc[c]
            o["A_tr"].append(A_tr); o["b_tr"].append(b_tr[j]); o["yty_tr"].append(float(yy_tr[j])); o["n_tr"].append(float(n_tr))
            o["A_te"].append(A_te); o["b_te"].append(b_te[j]); o["yty_te"].append(float(yy_te[j])); o["n_te"].append(float(n_te))
        print("pass 2", subs[p], flush=True)
        del X, Xc, Y

    # ---- fit all seven to every simulated dataset
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    n_mean = float(np.mean([len(d["y"]) for d in raw]))
    done = set()
    if a.skip_existing and os.path.exists(a.out):                     # the simulation above is seeded, so a restart regenerates the SAME datasets
        done = {(json.loads(l)["gen"], json.loads(l)["seed"]) for l in open(a.out) if l.strip()}
        print(f"skipping {len(done)} datasets already in {a.out}", flush=True)
    nuts_gens = set(a.nuts_gens.split(",")) if a.nuts_gens else None
    for (g, rep) in cells:
        if (g, rep) in done:
            continue
        sst = {k: np.array(v) for k, v in acc[(g, rep)].items()}
        row = {"gen": g, "seed": rep, "snr": 0.0, "n_patients": P, "fit_patients": P, "n_electrodes": 1, "common_frac": 0.0, "pool": "sum",
               "electrode_shift_sd": 0.0, "c2_strength": 1.0, "sim_max_times": None, "n_times": int(n_mean), "frac_train": 1.0, "knots": 2,
               "task": a.task, "fitters": {}, "truth": {"taus": TAUS.tolist(), "z": ZS, "h": [h.tolist() for h in gen[g]["h"]]}}
        per = {}
        for m in models:
            nuts = {"draws": a.draws, "tune": a.tune, "chains": a.chains, "cores": a.chains} if (a.nuts and rep < a.nuts_reps and (nuts_gens is None or g in nuts_gens)) else None
            r = fit(m, sst, TAUS, knots, n_starts=a.starts, seed=rep, maxiter=a.maxiter, nuts=nuts)
            ll, pp = heldout_ll(r, sst); pr, prp = heldout_pearson(r, sst); per[m] = pp
            h = surface(r, TAUS, knots, ZS); lo, hi = surface_band(r, TAUS, knots, ZS)
            row["fitters"][m] = {"heldout_ll": ll, "per_patient_ll": pp, "pearson": pr, "per_patient_pearson": prp, "logml": r["logml"], "elapsed_s": r["elapsed"],
                                 "hyp": r["hyp"], "h": h.tolist(), "h_lo": lo.tolist(), "h_hi": hi.tolist(), "nuts": r["nuts"], "opt": r["opt"]}
            print(f"  {a.task} generator {g} rep {rep} <- {m}: heldout ll {ll:.5f} r {pr:.4f} ({r['elapsed']:.0f}s)", flush=True)
        row["winner_argmax"], row["winner_parsimony"] = winners(per)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{a.task} {g} rep {rep}: argmax -> {row['winner_argmax']}, parsimony -> {row['winner_parsimony']}  [{(time.time() - t0) / 60:.0f} min]", flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True); ap.add_argument("--task", choices=("P3", "N400"), required=True)
    ap.add_argument("--max-subjects", type=int, default=None); ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--models", default=""); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--starts", type=int, default=1); ap.add_argument("--maxiter", type=int, default=150)
    ap.add_argument("--nuts", action="store_true", help="NUTS (R-hat) on the first --nuts-reps repetition of every generator")
    ap.add_argument("--nuts-reps", type=int, default=1)
    ap.add_argument("--nuts-gens", default="", help="comma list of generators whose datasets get NUTS (default: all). The two C2 fitters need ~1 h each per dataset")
    ap.add_argument("--skip-existing", action="store_true", help="restart safely: skip (generator, repetition) pairs already written to --out")
    ap.add_argument("--draws", type=int, default=400); ap.add_argument("--tune", type=int, default=400); ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    return run(build_parser().parse_args(argv))


def plot(argv=None):
    """Matrix (green/red), Pearson | R-hat | shape triple, and the same-shape overlay of the seven fits per generator, per task."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import figures as F
    ap = argparse.ArgumentParser(); ap.add_argument("--glob", default="results/erpcore7rec/*.jsonl"); ap.add_argument("--out", default="figures/erpcore7rec")
    a = ap.parse_args(argv)
    rows = F.dedupe(F.load(a.glob))
    for task in sorted({r.get("task") for r in rows if r.get("task")}):
        rt = [r for r in rows if r.get("task") == task]; out = os.path.join(a.out, task); os.makedirs(out, exist_ok=True)
        ref = F.pick_main(rt); main_rows = F.fig_matrix(rt, out, ref, tag=f"ERP CORE {task}: n = {rt[0]['n_patients']} subjects, real design and SNR")
        nuts_rows = [r for r in rt if any(f.get("nuts") for f in r["fitters"].values())]
        F.fig_triple(rt, main_rows, out, nuts_rows)
        # same-shape overlay: effect curve h(z_hi) - h(z_lo) of the truth vs the 7 fits, one panel per generator
        taus = np.array(rt[0]["truth"]["taus"]); fig, ax = plt.subplots(1, 6, figsize=(24, 3.6), sharex=True)
        for j, g in enumerate(F.GEN[1:]):
            rg = [r for r in main_rows if r["gen"] == g]
            if not rg:
                continue
            t = np.mean([np.array(r["truth"]["h"])[3] - np.array(r["truth"]["h"])[0] for r in rg], 0)
            ax[j].plot(taus, t, color="0.35", lw=3.5, alpha=0.7, label="truth")
            for m in F.GEN:
                c = np.mean([np.array(r["fitters"][m]["h"])[3] - np.array(r["fitters"][m]["h"])[0] for r in rg if m in r["fitters"]], 0)
                ax[j].plot(taus, c, color=F.COL[m], lw=1.1, label=m)
            ax[j].axhline(0, color="k", lw=0.4); ax[j].set_title(f"data from {g}", fontsize=9); ax[j].set_xlabel("lag (ms)")
        ax[0].set_ylabel("effect h(z_hi) - h(z_lo)"); ax[0].legend(fontsize=6.5, frameon=False, ncol=2)
        fig.suptitle(f"{task}: effect curve, truth vs the seven fits (mean over repetitions; mTRF is flat 0 by construction)", y=1.02)
        fig.savefig(os.path.join(out, "rec_overlay.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
        print(task, len(rt), "datasets ->", out)


if __name__ == "__main__":
    main()
