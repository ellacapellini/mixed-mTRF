"""ERP CORE through the SAME seven models (positive control on real EEG, no simulation).

    python -m mixed_trf erpcore7 --root data/erpcore/P3 --task P3 --out results/erpcore7/p3.jsonl [--learn-k 5,10,20,40] [--nuts]
    python -m mixed_trf plot-erpcore7 --glob 'results/erpcore7/*.jsonl' --out figures/erpcore7

Each subject is one unit (one ROI channel, E = 1); the modulator is binary (P3: target; N400: unrelated), so the surface h(tau, z) has only two
z-levels and C1 = C2 in function space - what differs between the seven models is the PRIOR over shapes (basis vs Matern vs SE; kappa-scaled vs
free vs surface).  There is no ground truth, so instead of 'recovery' we report:
  * held-out Pearson r on the last 25 % of each recording, (i) for the subject's own fit and (ii) for subjects NOT in the fit (population TRF only),
  * agreement of the fitted effect curve h(tau|z_hi) - h(tau|z_lo) with the independent epoch-averaged difference wave (shape correlation),
  * learning evolution: (ii) as a function of the number of subjects in the fit,
  * max R-hat over the hyperparameters with --nuts.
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
from .fitters import FITTERS, fit, heldout_pearson, surface
from .stats import hat_weights

L = 81
TAUS = np.arange(L) * 10.0


def subject_blocks(d, knots, L=L):
    """Dense design [S0 | S1 | G_k] with nuisance onsets (N400 primes) partialled out (Frisch-Waugh); returns (X, y)."""
    n = len(d["y"]); ev = d["event"]; z = d["z"]; W = hat_weights(z, knots)
    parts = [lag_design(ev, np.ones(len(ev)), n, L), lag_design(ev, z, n, L)] + [lag_design(ev, W[:, k], n, L) for k in range(len(knots))]
    X = sp.hstack(parts, format="csr").toarray(); y = d["y"].copy()
    if d["nuis"]:
        Xn = sp.hstack([lag_design(o, np.ones(len(o)), n, L) for o in d["nuis"]], format="csr").toarray()
        Xn -= Xn.mean(0); G = Xn.T @ Xn; G += 1e-6 * np.trace(G) / len(G) * np.eye(len(G))
        Xc = X - X.mean(0); X = Xc - Xn @ np.linalg.solve(G, Xn.T @ Xc); y = (y - y.mean()) - Xn @ np.linalg.solve(G, Xn.T @ (y - y.mean()))
    return X, y


def dense_stats(blocks, split=0.75):
    out = {k: [] for k in ("A_tr", "b_tr", "yty_tr", "n_tr", "A_te", "b_te", "yty_te", "n_te")}
    for X, y in blocks:                       # `blocks` may be a generator: only one subject's dense design is alive at a time
        n = len(y); ntr = int(n * split)
        m = X[:ntr].mean(0); Xc = X - m; mu, sd = y[:ntr].mean(), y[:ntr].std(); yc = (y - mu) / sd
        for tag, sl in (("tr", slice(0, ntr)), ("te", slice(ntr, n))):
            out["A_" + tag].append(Xc[sl].T @ Xc[sl]); out["b_" + tag].append(Xc[sl].T @ yc[sl])
            out["yty_" + tag].append(float(yc[sl] @ yc[sl])); out["n_" + tag].append(float(len(yc[sl])))
    return {k: np.array(v) for k, v in out.items()}


def sub_stats(st, idx):
    return {k: v[idx] for k, v in st.items()}


def pearson_new(res_mu, st, idx):
    """Population-only prediction for subjects NOT in the fit."""
    rs = []
    for q in idx:
        A, b, yy = st["A_te"][q], st["b_te"][q], st["yty_te"][q]; v = res_mu @ A @ res_mu
        rs.append(float(res_mu @ b / np.sqrt(max(v * yy, 1e-300))))
    return rs


def effect_curve(res, knots, zlo, zhi):
    D = len(res["mu"]); K = len(knots)
    Wm = hat_weights(np.array([zlo, zhi]), knots); M = np.zeros((L, D))
    M[:, L:2 * L] = (zhi - zlo) * np.eye(L)
    for k in range(K):
        M[:, (2 + k) * L:(3 + k) * L] = (Wm[1, k] - Wm[0, k]) * np.eye(L)
    m = M @ res["mu"]; sd = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", M, res["cov"], M), 0, None))
    return m, m - 1.645 * sd, m + 1.645 * sd


def epoch_diff(d, fs=100.0):
    n = len(d["y"]); ev = d["event"]; k0, k1 = int(0.2 * fs), int(0.8 * fs)
    ok = [i for i, o in enumerate(ev) if o - k0 >= 0 and o + k1 + 1 < n]
    ep = np.array([d["y"][ev[i] - k0:ev[i] + k1 + 1] - d["y"][ev[i] - k0:ev[i]].mean() for i in ok]); c = d["raw_cond"][ok]
    return (ep[c == 1].mean(0) - ep[c == 0].mean(0))[k0:k0 + L]


def run(a):
    root = a.root
    if not glob.glob(os.path.join(root, "sub-*")):
        inner = [x for x in sorted(glob.glob(os.path.join(root, "*"))) if glob.glob(os.path.join(x, "sub-*"))]
        root = inner[0] if inner else root
    subs = a.subjects.split(",") if a.subjects else sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "sub-*")))
    if a.max_subjects:
        subs = subs[:a.max_subjects]
    # ONE pass, one subject in memory at a time (a dense design is n x (2+K)L: ~0.5 GB for a long recording; 40 of them would not fit).
    # z is z-scored per subject, so the two levels differ by ~1e-3 between subjects: common knots from the first subject (3 decimals); every
    # other subject's z is then mapped to its own nearest knot by the hat weights (distortion <= 1e-3).
    parts, diffs, knots = [], [], None
    for i, sub_id in enumerate(subs):
        d = load_subject(root, sub_id, a.task, fs=100.0)
        if knots is None:
            knots = np.unique(np.round(d["z"], 3))
            if len(knots) != 2:
                raise SystemExit(f"expected a binary modulator, found {len(knots)} levels")
        parts.append(dense_stats([subject_blocks(d, knots)]))
        diffs.append(epoch_diff(d)); print("processed", sub_id, flush=True)
        del d
    st = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    zlo, zhi = knots[0], knots[-1]
    diffs = np.array(diffs); diff_mean = diffs.mean(0); diff_se = diffs.std(0, ddof=1) / np.sqrt(len(diffs))
    P = len(subs)
    rng = np.random.default_rng(0)
    # LEARNING EVOLUTION with a FIXED set of held-out subjects: the last `n_hold` subjects are never fitted; k subjects are drawn from the rest
    # and every k is scored on the SAME held-out people (paired across k and across models).  (v5 scored each k on its own complement, which changes
    # with k and made the curves non-monotone.)
    n_hold = min(a.n_hold, max(P // 4, 1)); pool = np.arange(P - n_hold); hold = np.arange(P - n_hold, P)
    row = {"task": a.task, "n_subjects": P, "n_hold": int(n_hold), "knots": knots.tolist(), "taus": TAUS.tolist(), "epoch_diff": diff_mean.tolist(), "epoch_diff_se": diff_se.tolist(), "runs": []}
    jobs = [(P, 0, np.arange(P), np.array([], int), False)]                       # the full fit (all subjects): effect curve, own-fit Pearson, R-hat
    ks = sorted({int(k) for k in a.learn_k.split(",") if k and int(k) <= len(pool)}) if a.learn_k else []
    for k in ks:
        for rep in range(1 if k == len(pool) else a.learn_reps):
            idx = pool if k == len(pool) else np.sort(rng.choice(pool, k, replace=False)); jobs.append((k, rep, idx, hold, True))
    for k, rep, idx, rest, learn in jobs:
        sub = sub_stats(st, idx); rec = {"k": k, "rep": rep, "learn": learn, "fitters": {}}
        for m in (a.models.split(",") if a.models else FITTERS):
            nuts = {"draws": a.draws, "tune": a.tune, "chains": a.chains, "cores": a.chains} if (a.nuts and not learn) else None
            r = fit(m, sub, TAUS, knots, n_starts=a.starts, seed=rep, maxiter=a.maxiter, nuts=nuts)
            pw, _ = heldout_pearson(r, sub)
            f = {"pearson_within": pw, "elapsed_s": r["elapsed"], "hyp": r["hyp"], "nuts": r["nuts"]}
            if len(rest):
                pn = pearson_new(r["mu"], st, rest); f["pearson_new"] = float(np.mean(pn)); f["per_subject_pearson_new"] = pn
            if not learn:
                c, lo, hi = effect_curve(r, knots, zlo, zhi); f["effect"] = c.tolist(); f["effect_lo"] = lo.tolist(); f["effect_hi"] = hi.tolist()
                f["effect_corr_epoch"] = float(np.corrcoef(c, diff_mean)[0, 1]) if c.std() > 0 else None
                f["per_subject_pearson_within"] = heldout_pearson(r, sub)[1]
            rec["fitters"][m] = f
            print(f"  k={k} rep={rep} {m}: within r {pw:.4f}" + (f", unseen-subject r {f['pearson_new']:.4f}" if "pearson_new" in f else ""), flush=True)
        row["runs"].append(rec)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True); ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--subjects", default=""); ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--models", default=""); ap.add_argument("--learn-k", default=""); ap.add_argument("--learn-reps", type=int, default=5); ap.add_argument("--n-hold", type=int, default=10)
    ap.add_argument("--starts", type=int, default=2); ap.add_argument("--maxiter", type=int, default=150)
    ap.add_argument("--nuts", action="store_true"); ap.add_argument("--draws", type=int, default=300); ap.add_argument("--tune", type=int, default=300); ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    return run(build_parser().parse_args(argv))


# ----------------------------------------------------------------------------------------------- figures
def plot(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import COL, GEN
    ap = argparse.ArgumentParser(); ap.add_argument("--glob", default="results/erpcore7/*.jsonl"); ap.add_argument("--out", default="figures/erpcore7")
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for f in sorted(glob.glob(a.glob)) for l in open(f) if l.strip().startswith("{")]
    for task in sorted({r["task"] for r in rows}):
        r = [x for x in rows if x["task"] == task][-1]; taus = np.array(r["taus"]); full = [q for q in r["runs"] if q["k"] == r["n_subjects"]][0]
        fig, ax = plt.subplots(1, 4, figsize=(24, 5.2))
        e = np.array(r["epoch_diff"]); se = np.array(r["epoch_diff_se"]); sc = lambda c: float(np.array(c) @ e / (np.array(c) @ np.array(c))) if np.any(c) else 1.0
        ax[0].fill_between(taus, e - 1.645 * se, e + 1.645 * se, color="k", alpha=0.15, lw=0); ax[0].plot(taus, e, "k", lw=3, alpha=0.6, label="epoch-average difference wave (independent estimate)")
        for m in GEN:
            f = full["fitters"].get(m)
            if f and "effect" in f:
                if f["effect_corr_epoch"] is None:
                    ax[0].plot(taus, np.zeros_like(taus), color=COL[m], lw=1.6, ls="--", label=f"{m}: flat 0 (no modulation term; r undefined)")
                else:
                    ax[0].plot(taus, np.array(f["effect"]) * sc(f["effect"]), color=COL[m], lw=1.2, label=f"{m} (r = {f['effect_corr_epoch']:.2f})")
        ax[0].axhline(0, color="k", lw=0.4); ax[0].set_xlabel("lag (ms)"); ax[0].set_title(f"{task}: effect curve h(z_hi) - h(z_lo), fitted vs epoch average\n(fits rescaled by one LS factor: shape only)", fontsize=9)
        ax[0].legend(fontsize=6.5, frameon=False)
        ms = [m for m in GEN if m in full["fitters"]]
        # (2) PAIRED gain over the standard mTRF, per subject, own recording, last 25 %: the unpaired bar chart of v5 had CIs wider than the differences
        base = np.array(full["fitters"]["mTRF"]["per_subject_pearson_within"]); P_ = len(base)
        for i, m in enumerate([q for q in ms if q != "mTRF"]):
            d = np.array(full["fitters"][m]["per_subject_pearson_within"]) - base
            ax[1].errorbar(d.mean(), i, xerr=1.645 * d.std(ddof=1) / np.sqrt(P_), fmt="o", color=COL[m], capsize=3)
        mm = [q for q in ms if q != "mTRF"]; ax[1].set_yticks(range(len(mm))); ax[1].set_yticklabels(mm); ax[1].axvline(0, color="k", lw=0.6)
        ax[1].set_xlabel("gain in held-out Pearson r over the standard mTRF"); ax[1].set_title(f"paired gain over mTRF per subject (mean, 90 % CI, n = {P_})\nown recording, last 25 % of the time series", fontsize=9)
        # (3) learning on a FIXED set of unseen subjects, gain over mTRF
        lrn = [q for q in r["runs"] if q.get("learn")]
        if lrn:
            kk = sorted({q["k"] for q in lrn})
            for m in [q for q in ms if q != "mTRF"]:
                y = [np.mean([np.mean(np.array(q["fitters"][m]["per_subject_pearson_new"]) - np.array(q["fitters"]["mTRF"]["per_subject_pearson_new"])) for q in lrn if q["k"] == k_]) for k_ in kk]
                ax[2].plot(kk, y, "o-", color=COL[m], label=m, lw=1.3, ms=3)
            ax[2].axhline(0, color="k", lw=0.6); ax[2].set_xlabel("subjects used to fit"); ax[2].set_ylabel("gain over mTRF in Pearson r on the SAME unseen subjects")
            ax[2].set_title(f"learning evolution: {r.get('n_hold', '?')} subjects never fitted, scored at every k\n(mean of {max(q['rep'] for q in lrn) + 1} random draws of the k fitted subjects)", fontsize=9)
        # (4) R-hat on the real data (all subjects), 1.01 line
        rh = [(m, (full["fitters"][m].get("nuts") or {}).get("max_rhat"), (full["fitters"][m].get("nuts") or {}).get("min_ess")) for m in ms]
        if any(v for _, v, _ in rh):
            for i, (m, v, ess) in enumerate(rh):
                if v:
                    ax[3].plot(v, i, "o", color=COL[m]); ax[3].text(v + 0.0004, i, f"{v:.3f}  (min ESS {ess:.0f})", va="center", fontsize=7)
            ax[3].set_yticks(range(len(ms))); ax[3].set_yticklabels(ms); ax[3].axvline(1.01, color="r", ls="--"); ax[3].set_xlim(0.999, max(1.03, max(v for _, v, _ in rh if v) + 0.012))
            ax[3].set_xlabel("max R-hat over hyperparameters (red line = 1.01)"); ax[3].set_title("MCMC convergence on the real data (NUTS on the hyperparameters)", fontsize=9)
        else:
            ax[3].axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"erp7_{task}.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    print("->", a.out)
