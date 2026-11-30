"""ERP CORE positive control: per-subject TRF with a binary modulator, then a group-level t-interval.

Model per subject (ROI channel y, z-scored):  y(t) = sum_tau [h0(tau) + h1(tau) z_k] e(t - tau)  (+ nuisance onsets)
  P3   : e = every stimulus, z = target (z-scored)          expected: h1 > 0 at ~300-600 ms at Pz
  N400 : e = target words, z = unrelated (z-scored); primes enter as a nuisance TRF      expected: h1 < 0 at ~300-500 ms at CPz
Reported: group h1(tau) with a 90 % t-interval, the window-mean of h1, the first-order gain/shift/width of h1 relative to h0
(CAUTION: for an additive difference wave this decomposition is descriptive only), and the epoch-average ERP difference as an
independent check (h1 should match diff * sd(raw condition)).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import scipy.sparse as sp

from ..core.design import lag_design
from ..data.erpcore import TASKS, load_subject
from ..estimators.decomposition import decompose
from ..estimators.ridge import ridge_cv_c, ridge_fit
from ..evaluation.inference import t_interval

CS = np.logspace(-3, 3, 13)         # wide grid: the first run hit the old upper edge (c = 10) for several subjects
WIN = {"P3": (300.0, 600.0), "N400": (300.0, 500.0)}
EXPECT = {"P3": +1, "N400": -1}


def fit_subject(d, L=81, dt_ms=10.0):
    n = len(d["y"]); ev = d["event"]
    blocks = [lag_design(ev, np.ones(len(ev)), n, L), lag_design(ev, d["z"], n, L)]
    blocks += [lag_design(o, np.ones(len(o)), n, L) for o in d["nuis"]]
    X = sp.hstack(blocks, format="csr")
    # centre design columns (per-unit intercept profiled out), as in the Bayesian models
    Xd = X.toarray(); Xd -= Xd.mean(0)
    X = sp.csr_matrix(Xd)
    yc = d["y"] - d["y"].mean()
    c = ridge_cv_c(X, yc, cs=CS)
    w = ridge_fit(Xd.T @ Xd, Xd.T @ yc, c)
    taus = np.arange(L) * dt_ms
    h0, h1 = w[:L], w[L:2 * L]
    # epoch-average difference (independent check)
    fs = d["fs"]; k0, k1 = int(0.2 * fs), int(0.8 * fs)
    ok = [o for o in ev if o - k0 >= 0 and o + k1 + 1 < n]; cond = d["raw_cond"][[i for i, o in enumerate(ev) if o in set(ok)]]
    ep = np.array([d["y"][o - k0:o + k1 + 1] - d["y"][o - k0:o].mean() for o in ok])
    diff = ep[cond == 1].mean(0) - ep[cond == 0].mean(0)
    diff_tau = diff[k0:k0 + L] # tau = 0..800 ms at 10 ms (fs = 100)
    sd_raw = d["raw_cond"].std()
    return {"sub": d["sub"], "ridge_c": float(c), "ridge_at_edge": bool(c >= CS[-1] or c <= CS[0]), "n_events": int(len(ev)), "duration_s": round(n / fs),
            "taus": taus.tolist(), "h0": h0.tolist(), "h1": h1.tolist(), "erp_diff_h1_scale": (diff_tau * sd_raw).tolist()}


def subject_design(d, L=81):
    """Dense centred design [S0 S1] for the event of interest, with nuisance onsets (e.g. N400 primes) partialled out
    (Frisch-Waugh), and the matching residualised y.  -> (X (n, 2L), y (n,))."""
    n = len(d["y"]); ev = d["event"]
    Xa = sp.hstack([lag_design(ev, np.ones(len(ev)), n, L), lag_design(ev, d["z"], n, L)], format="csr").toarray()
    y = d["y"] - d["y"].mean(); Xa -= Xa.mean(0)
    if d["nuis"]:
        Xn = sp.hstack([lag_design(o, np.ones(len(o)), n, L) for o in d["nuis"]], format="csr").toarray(); Xn -= Xn.mean(0)
        G = Xn.T @ Xn; G += 1e-6 * np.trace(G) / len(G) * np.eye(len(G))
        Xa = Xa - Xn @ np.linalg.solve(G, Xn.T @ Xa); y = y - Xn @ np.linalg.solve(G, Xn.T @ y)
    return Xa, y


def bayes_group(rows_data, model, L=81, draws=500, tune=500, chains=4, seed=0, sd1=0.1):
    """Fit one '-ss' model with every SUBJECT as one unit (patient-level hierarchy), return the posterior of the population TRF."""
    from ..models.pop_trf import prepare_suffstats
    from ..models.registry import fit
    designs, ys = [], []
    for d in rows_data:
        X, y = subject_design(d, L); designs.append(X); ys.append(y)
    ss = prepare_suffstats(designs, ys, center_design=False)
    taus = np.arange(L) * 10.0
    res = fit(model, ss, np.arange(len(designs)), taus, draws=draws, tune=tune, chains=chains, cores=chains, seed=seed, sd0_prior=(0.5, sd1))
    return res, taus


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="BIDS folder holding sub-XXX/ (one task)")
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--subjects", default="", help="comma list, default all sub-* found")
    ap.add_argument("--fs", type=float, default=100.0)
    ap.add_argument("--bayes", default="", help="also fit these '-ss' models, comma list (e.g. A-pop-ss,B-pop-amp-ss,B-pop-hyp-ss)")
    ap.add_argument("--draws", type=int, default=500); ap.add_argument("--tune", type=int, default=500); ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--sd1", type=float, default=0.1, help="prior scale of the modulation TRF h1 (the simulation default 0.1 may be too tight for real EEG; check sensitivity)")
    ap.add_argument("--learn-k", default="", help="learning evolution: refit on k subjects, comma list (e.g. 5,10,20,40); needs --bayes")
    ap.add_argument("--learn-reps", type=int, default=3, help="random subject subsets per k")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = a.root
    if not glob.glob(os.path.join(root, "sub-*")): # allow pointing at the parent of the BIDS folder
        inner = [d for d in sorted(glob.glob(os.path.join(root, "*"))) if glob.glob(os.path.join(d, "sub-*"))]
        if inner:
            root = inner[0]; print(f"using BIDS folder: {root}")
    a.root = root
    subs = a.subjects.split(",") if a.subjects else sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "sub-*")))
    if not subs:
        raise SystemExit(f"no sub-* folders found in {a.root!r} (or one level below). Point --root at the folder that contains sub-001, sub-002, ...")
    rows, data = [], []
    for s in subs:
        t0 = time.time(); d = load_subject(a.root, s, a.task, fs=a.fs); r = fit_subject(d); r["task"] = a.task; r["roi"] = d["roi"]
        rows.append(r); print(f"{s}: ridge c={r['ridge_c']:.3g}{'  AT GRID EDGE' if r['ridge_at_edge'] else ''}  ({time.time() - t0:.0f}s)")
        if a.bayes:
            data.append(d)
    taus = np.array(rows[0]["taus"]); H1 = np.array([r["h1"] for r in rows]); H0 = np.array([r["h0"] for r in rows])
    m, lo, hi = t_interval(H1) if len(rows) > 1 else (H1[0], H1[0], H1[0])
    lo_, hi_ = WIN[a.task]; w = (taus >= lo_) & (taus <= hi_)
    wm = H1[:, w].mean(1); wmm, wlo, whi = t_interval(wm[:, None]) if len(rows) > 1 else (wm, wm, wm)
    dec = [decompose(h0, h1, taus, window=(250.0, 600.0)) for h0, h1 in zip(H0, H1)]
    summ = {"task": a.task, "roi": rows[0]["roi"], "n_subjects": len(rows), "window_ms": [lo_, hi_],
            "expected_sign": EXPECT[a.task], "window_mean_h1": float(wmm[0]), "window_mean_h1_90ci": [float(wlo[0]), float(whi[0])],
            "per_subject_window_mean_h1": wm.tolist(), "n_ridge_at_grid_edge": int(sum(r["ridge_at_edge"] for r in rows)), "n_subjects_expected_sign": int((np.sign(wm) == EXPECT[a.task]).sum()),
            "claim_beyond_zero_expected_sign": bool((wlo[0] > 0) if EXPECT[a.task] > 0 else (whi[0] < 0)),
            "decomp_gain_shift_width_per_subject": dec,
            "group_h1": {"taus": taus.tolist(), "mean": m.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}}
    bayes_out = []
    for mname in [m for m in a.bayes.split(",") if m]:
        t0 = time.time(); res, taus_b = bayes_group(data, mname, draws=a.draws, tune=a.tune, chains=a.chains, sd1=a.sd1)
        hp = res.h_pop.reshape(-1, 2, len(taus_b)); wsel = (taus_b >= lo_) & (taus_b <= hi_)
        wmean = hp[:, 1, wsel].mean(1)
        div = int(res.trace.sample_stats["diverging"].sum())
        bayes_out.append({"model": mname, "elapsed_s": time.time() - t0, "n_divergences": div,
                          "window_mean_h1": float(wmean.mean()), "window_mean_h1_90ci": [float(np.percentile(wmean, 5)), float(np.percentile(wmean, 95))],
                          "h1": {"taus": taus_b.tolist(), "mean": hp[:, 1].mean(0).tolist(), "lo": np.percentile(hp[:, 1], 5, 0).tolist(), "hi": np.percentile(hp[:, 1], 95, 0).tolist()},
                          "h0_mean": hp[:, 0].mean(0).tolist()})
        print(f"{mname}: window-mean h1 {wmean.mean():+.3f}  90% [{np.percentile(wmean, 5):+.3f}, {np.percentile(wmean, 95):+.3f}]  div {div}  ({time.time() - t0:.0f}s)")
    summ["bayes"] = bayes_out
    learn = []
    if a.learn_k and a.bayes:
        rng = np.random.default_rng(0); wsel = (taus >= lo_) & (taus <= hi_)
        for k in [int(x) for x in a.learn_k.split(",") if int(x) <= len(data)]:
            for rep in range(a.learn_reps if k < len(data) else 1):
                idx = np.sort(rng.choice(len(data), k, replace=False)) if k < len(data) else np.arange(len(data))
                wk = H1[idx][:, w].mean(1); mk, lk, hk = t_interval(wk[:, None]) if k > 1 else (wk, wk, wk)
                learn.append({"model": "ridge+t", "k": k, "rep": rep, "window_mean_h1": float(mk[0]), "ci": [float(lk[0]), float(hk[0])]})
                for mname in [m for m in a.bayes.split(",") if m]:
                    res, tb = bayes_group([data[i] for i in idx], mname, draws=a.draws, tune=a.tune, chains=a.chains, sd1=a.sd1, seed=rep)
                    wm_ = res.h_pop.reshape(-1, 2, len(tb))[:, 1, wsel].mean(1)
                    learn.append({"model": mname, "k": k, "rep": rep, "window_mean_h1": float(wm_.mean()),
                                  "ci": [float(np.percentile(wm_, 5)), float(np.percentile(wm_, 95))],
                                  "n_divergences": int(res.trace.sample_stats["diverging"].sum())})
                    print(f"learn k={k} rep={rep} {mname}: {wm_.mean():+.3f}", flush=True)
    summ["learning"] = learn
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps({"summary": summ}) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("group_h1", "decomp_gain_shift_width_per_subject", "bayes")}, indent=1))


if __name__ == "__main__":
    main()