"""Train/test sufficient statistics on a common surface design, per patient (electrodes pooled; they share the patient's words).

Columns: [S0 | S1 | G_1 .. G_K], with S0 = lagged all-word impulses, S1 = z-weighted, G_k = hat-function(z; knot k)-weighted.
(sum_k G_k = S0.)  Every fitter uses a sub-set of these columns, so the 7 models see IDENTICAL data and an identical train/test split
(first 75 % of the recording trains, last 25 % scores).  Columns are centred on the training mean, y per electrode likewise.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..core.design import lag_design


def hat_weights(z, knots):
    z = np.clip(z, knots[0], knots[-1])
    j = np.clip(np.searchsorted(knots, z) - 1, 0, len(knots) - 2)
    f = (z - knots[j]) / (knots[j + 1] - knots[j])
    W = np.zeros((len(z), len(knots)))
    W[np.arange(len(z)), j] = 1 - f
    W[np.arange(len(z)), j + 1] = f
    return W


def make_knots(patients, K=5, qs=None):
    z = np.concatenate([p["z"] for p in patients])
    qs = np.linspace(0.05, 0.95, K) if qs is None else qs
    return np.quantile(z, qs)


def build_stats(patients, L, knots, n_times, split=0.75, n_patients=None, frac_train=1.0, pool="sum"):
    """pool = "sum": electrodes are treated as INDEPENDENT replicates (stats summed, n = E n_times): exact when the noise is independent across
    electrodes.  pool = "mean": the patient's electrode-mean channel is fitted as ONE series (n = n_times): robust to noise shared across
    electrodes (a common reference, real iEEG), where "sum" is over-confident by up to ~E.   frac_train < 1 uses only the first frac_train of the TRAINING segment (learning-curve axis)."""
    P = len(patients) if n_patients is None else n_patients
    K = len(knots)
    D = (K + 2) * L
    n_tr_full = int(n_times * split)
    n_tr = int(n_tr_full * frac_train)
    out = {k: [] for k in ("A_tr", "b_tr", "yty_tr", "n_tr", "A_te", "b_te", "yty_te", "n_te")}
    for p in patients[:P]:
        on, z = p["onsets"], p["z"]
        W = hat_weights(z, knots)
        blocks = [lag_design(on, np.ones(len(on)), n_times, L), lag_design(on, z, n_times, L)]
        blocks += [lag_design(on, W[:, k], n_times, L) for k in range(K)]
        X = sp.hstack(blocks, format="csr")
        tr, te = X[:n_tr], X[n_tr_full:]
        m = np.asarray(tr.mean(axis=0)).ravel()
        ys = [p["y"].mean(0)] if pool == "mean" else list(p["y"])
        E = len(ys)
        A_tr = (tr.T @ tr).toarray() - n_tr * np.outer(m, m)
        cs_te = np.asarray(te.sum(axis=0)).ravel(); n_te = te.shape[0]
        A_te = (te.T @ te).toarray() - np.outer(cs_te, m) - np.outer(m, cs_te) + n_te * np.outer(m, m)
        b_tr = np.zeros(D); b_te = np.zeros(D); yy_tr = 0.0; yy_te = 0.0
        for y in ys:
            mu, sd = y[:n_tr].mean(), y[:n_tr].std()
            yt = (y[:n_tr] - mu) / sd; ye = (y[n_tr_full:] - mu) / sd
            b_tr += tr.T @ yt                                   # yt has zero mean: centring X changes nothing
            b_te += te.T @ ye - m * ye.sum()
            yy_tr += yt @ yt; yy_te += ye @ ye
        out["A_tr"].append(E * A_tr); out["b_tr"].append(b_tr); out["yty_tr"].append(yy_tr); out["n_tr"].append(E * n_tr)
        out["A_te"].append(E * A_te); out["b_te"].append(b_te); out["yty_te"].append(yy_te); out["n_te"].append(E * n_te)
    return {k: np.array(v) for k, v in out.items()}
