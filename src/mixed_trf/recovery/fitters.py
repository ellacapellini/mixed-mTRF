"""The seven fitters. Every one is linear-Gaussian in the TRF coefficients given a few hyperparameters, so coefficients are integrated
out EXACTLY (collapsed marginal likelihood, docs/marginal_likelihood.md) and the hyperparameters are fitted by maximising the
(weakly regularised) marginal likelihood (empirical Bayes, multi-start L-BFGS).  Fast enough for hundreds of cells; full NUTS is the
follow-up for the diagonal / key cells (that gives R-hat, divergences, LOO).

    mTRF   ONE ridge TRF from all patients' data, h0 only, ridge sd by evidence (the standard group mTRF; no surprisal)
    A-C1   h(tau,z) = Phi mu (1 + kappa z): bilinear, kappa a shared scalar (given kappa the design is linear)
    A-C2   h = Phi (mu + z beta)                                    population + patient amplitude hierarchy
    B*-C1  h = h0 + z h1, GP(Matern52 | SE) priors on h0, h1        same hierarchy
    B*-C2  h = h0 + z h1 + g(tau, z),  g ~ GP(k_tau (x) k_SE(z))  over K knots in z   <- nothing imposed about HOW surprisal changes shape
Scoring: held-out log-likelihood on the last 25 % of each recording, using each model's posterior-mean patient TRFs.
"""
from __future__ import annotations

import time

import numpy as np
import pytensor
import pytensor.tensor as pt
import scipy.optimize as so

from ..models.basis import make_raised_cosine_basis
from ..models.kernels_pt import _build_kernel_pt
from ..models.pop_trf_marg import _marg_loglik_pt, marg_loglik_np

FITTERS = ["mTRF", "A-C1", "A-C2", "BM-C1", "BM-C2", "BSE-C1", "BSE-C2"]


def _bdiag(blocks):
    r = sum(b.shape[0] for b in blocks); c = sum(b.shape[1] for b in blocks)
    out = pt.zeros((r, c)); i = j = 0
    for b in blocks:
        out = pt.set_subtensor(out[i:i + b.shape[0], j:j + b.shape[1]], b)
        i += b.shape[0]; j += b.shape[1]
    return out


class Spec:
    """A flat parameter vector with log-normal priors; helper to unpack."""
    def __init__(self):
        self.names, self.size, self.mu, self.sd = [], 0, [], []

    def add(self, name, mu, sd):
        self.names.append(name); self.mu.append(mu); self.sd.append(sd); return len(self.names) - 1

    def unpack(self, x):
        return {n: x[i] for i, n in enumerate(self.names)}

    def logprior(self, x):
        mu, sd = np.array(self.mu), np.array(self.sd)
        return -0.5 * pt.sum(((x - mu) / sd) ** 2)


def _noise_plugin(A, b, yty, n, cols):
    s = []
    for q in range(len(n)):
        Aq = A[q][np.ix_(cols, cols)]; bq = b[q][cols]
        w = np.linalg.solve(Aq + 1e-6 * np.trace(Aq) / len(cols) * np.eye(len(cols)), bq)
        s.append(np.sqrt(max(yty[q] - bq @ w, 1e-9) / n[q]))
    return np.array(s)


def _lag_gp_chol(kind, taus, ell):
    jit = 1e-4 if kind == "SE" else 1e-6
    return pt.linalg.cholesky(_build_kernel_pt("squared_exponential" if kind == "SE" else "matern52", taus, ell, 1.0) + jit * np.eye(len(taus)))


def fit(name, st, taus, knots, *, n_starts=2, seed=0, maxiter=120, nuts=None):
    """st: output of stats.build_stats. Returns dict(theta (P,D) posterior-mean coefficients in the FULL column layout,
    mu (D,), s (P,), hyp, logml, elapsed)."""
    t0 = time.time()
    L = len(taus); K = len(knots); D = (K + 2) * L; P = len(st["n_tr"])
    A, b, yty, n = st["A_tr"], st["b_tr"], st["yty_tr"], st["n_tr"]
    taus_t = np.asarray(taus, float)
    cols0, cols1 = np.arange(L), np.arange(L, 2 * L)
    kind = "SE" if name.startswith("BSE") else "M"
    m0 = name == "M0"                                     # diagnostic 8th model: HIERARCHICAL GP with h0 only (no surprisal term) - separates "no modulation" from "no hierarchy" in the mTRF column
    fam = "mTRF" if name == "mTRF" else ("B" if m0 else name.split("-")[0][0])            # 'A' or 'B'
    c2 = name in ("BM-C2", "BSE-C2")
    use_cols = np.arange(D) if c2 else (cols0 if (name == "mTRF" or m0) else np.arange(2 * L))
    s = _noise_plugin(A, b, yty, n, use_cols)

    if name == "mTRF":                                    # standard group mTRF: ONE ridge TRF from all patients' data, sd by evidence (1-D)
        Aq = sum(A[q][np.ix_(cols0, cols0)] / s[q] ** 2 for q in range(P)); bq = sum(b[q][cols0] / s[q] ** 2 for q in range(P))
        best = None
        for lsd in np.linspace(np.log(0.01), np.log(3.0), 60):
            sd = np.exp(lsd); C = np.linalg.cholesky(np.eye(L) + sd ** 2 * Aq); T = np.linalg.solve(C, sd * bq)
            val = 0.5 * T @ T - np.log(np.diag(C)).sum()
            if best is None or val > best[0]:
                best = (val, sd)
        sd = best[1]; w = np.linalg.solve(np.eye(L) / sd ** 2 + Aq, bq)
        theta = np.zeros((P, D)); theta[:, cols0] = w; mu = np.zeros(D); mu[cols0] = w
        cov = np.zeros((D, D)); cov[np.ix_(cols0, cols0)] = np.linalg.inv(np.eye(L) / sd ** 2 + Aq)
        diag = _nuts_mtrf(Aq, bq, L, sd, nuts, seed) if nuts else None      # the mTRF's ONE hyperparameter (ridge sd) sampled with NUTS too -> it gets an R-hat like the others
        return {"theta": theta, "mu": mu, "cov": cov, "s": s, "hyp": {"ridge_sd": float(sd)}, "logml": float(best[0]), "elapsed": time.time() - t0, "nuts": diag, "opt": {"success": True, "nit": 0, "hit_maxiter": False, "at_bound": []}}

    sp_ = Spec()
    sp_.add("log_sd_pop0", np.log(0.5), 1.0); sp_.add("log_sd_pat0", np.log(0.25), 1.0)
    if not m0:
        sp_.add("log_sd_pop1", np.log(0.1), 1.0); sp_.add("log_sd_pat1", np.log(0.05), 1.0)
    if fam == "B":
        sp_.add("log_ell0", np.log(80.0), 0.6)
        if not m0:
            sp_.add("log_ell1", np.log(80.0), 0.6)
    if name == "A-C1":
        sp_.add("kappa", 0.0, 0.5)
    if c2:
        sp_.add("log_sd_popg", np.log(0.1), 1.0); sp_.add("log_sd_patg", np.log(0.05), 1.0)
        sp_.add("log_ell_g", np.log(80.0), 0.6); sp_.add("log_ell_s", np.log(1.5), 0.5)
    Phi = make_raised_cosine_basis(n_basis=30, tau_max=float(taus_t.max()), c=60.0).eval(taus_t) if fam == "A" else None
    zk = np.asarray(knots, float)

    def build(x):
        h = sp_.unpack(x)
        e = lambda k: pt.exp(h[k])
        if fam == "A":
            B0 = B1 = pt.as_tensor_variable(Phi)
        else:
            B0 = _lag_gp_chol(kind, taus_t, e("log_ell0")); B1 = None if m0 else _lag_gp_chol(kind, taus_t, e("log_ell1"))
        if m0:
            return A[:, cols0][:, :, cols0], b[:, cols0], e("log_sd_pop0") * B0, [e("log_sd_pat0") * B0] * P
        if name == "A-C1":                               # one block: mu; design = S0 + kappa S1
            kap = h["kappa"]
            A00, A01, A11 = A[:, :L, :L], A[:, :L, L:2 * L], A[:, L:2 * L, L:2 * L]
            Aeff = A00 + kap * (A01 + np.transpose(A01, (0, 2, 1))) + kap ** 2 * A11
            beff = b[:, :L] + kap * b[:, L:2 * L]
            return Aeff, beff, e("log_sd_pop0") * B0, [e("log_sd_pat0") * B0] * P
        pop = [e("log_sd_pop0") * B0, e("log_sd_pop1") * B1]; pat = [e("log_sd_pat0") * B0, e("log_sd_pat1") * B1]
        if c2:
            Ks = pt.exp(-0.5 * ((zk[:, None] - zk[None, :]) / e("log_ell_s")) ** 2) + 1e-6 * np.eye(K)
            Ls = pt.linalg.cholesky(Ks); Bg = _lag_gp_chol(kind, taus_t, e("log_ell_g"))
            G = pt.linalg.kron(Ls, Bg)
            pop.append(e("log_sd_popg") * G); pat.append(e("log_sd_patg") * G)
        return A[:, use_cols][:, :, use_cols], b[:, use_cols], _bdiag(pop), [_bdiag(pat)] * P

    x = pt.dvector("x")
    Aeff, beff, Spop, Spat = build(x)
    ll = _marg_loglik_pt(Aeff, beff, yty, n, Spat, Spop, s)
    obj = -(ll + sp_.logprior(x))
    f0 = pytensor.function([x], [obj, pt.grad(obj, x)])

    def f(v):                                            # a numerically failing point (Cholesky) must not kill the fit: huge objective, zero gradient
        try:
            o, g_ = f0(v)
            if not np.isfinite(o) or not np.all(np.isfinite(g_)):
                raise FloatingPointError
            return o, g_
        except Exception:
            return np.array(1e12), np.zeros(len(v))
    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_starts):
        x0 = np.array(sp_.mu) + (0.0 if k == 0 else 0.4 * rng.normal(size=len(sp_.mu)))
        r = so.minimize(lambda v: tuple(map(np.asarray, f(v))), x0, jac=True, method="L-BFGS-B",
                        bounds=[(m - 4 * sd, m + 4 * sd) for m, sd in zip(sp_.mu, sp_.sd)], options={"maxiter": maxiter})
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise RuntimeError(f"{name}: every optimiser start failed")
    xh = best.x
    lo_b = np.array([m - 4 * sd for m, sd in zip(sp_.mu, sp_.sd)]); hi_b = np.array([m + 4 * sd for m, sd in zip(sp_.mu, sp_.sd)])
    opt = {"success": bool(best.success), "nit": int(best.nit), "hit_maxiter": bool(best.nit >= maxiter),
           "at_bound": [nm for nm, v, lo, hi in zip(sp_.names, xh, lo_b, hi_b) if v <= lo + 1e-3 or v >= hi - 1e-3]}
    diag = _nuts_diag(sp_, build, yty, n, s, P, xh, nuts, seed) if nuts else None
    g = pytensor.function([x], [pt.as_tensor_variable(Aeff), pt.as_tensor_variable(beff), Spop, Spat[0]], on_unused_input="ignore")
    Ae, be, Sp_pop, Sp_pat = g(xh)
    S_p = [Sp_pat] * P
    # exact posterior means: mu, then patient deviations
    mu_c, d, cov_c = _posterior_means(Ae, be, S_p, Sp_pop, s)
    theta = np.zeros((P, D)); mu = np.zeros(D)
    if name == "A-C1":
        kap = float(xh[sp_.names.index("kappa")])
        for q in range(P):
            m_q = mu_c + d[q]
            theta[q, :L] = m_q; theta[q, L:2 * L] = kap * m_q
        mu[:L] = mu_c; mu[L:2 * L] = kap * mu_c
        T = np.zeros((D, L)); T[:L] = np.eye(L); T[L:2 * L] = kap * np.eye(L); cov = T @ cov_c @ T.T
    else:
        theta[:, use_cols] = mu_c[None, :] + d; mu[use_cols] = mu_c
        cov = np.zeros((D, D)); cov[np.ix_(use_cols, use_cols)] = cov_c
    hyp = {k: float(np.exp(v)) if k.startswith("log_") else float(v) for k, v in zip(sp_.names, xh)}
    return {"theta": theta, "mu": mu, "cov": cov, "s": s, "hyp": hyp, "logml": float(-best.fun), "elapsed": time.time() - t0, "nuts": diag, "opt": opt}


def _nuts_mtrf(Aq, bq, L, sd0, nuts, seed):
    """NUTS on log(ridge sd) of the group mTRF; same marginal likelihood as the grid search (coefficients integrated out), prior N(log 0.5, 1)."""
    import arviz as az
    import pymc as pm
    t0 = time.time(); Aq_t = pt.as_tensor_variable(Aq); bq_t = pt.as_tensor_variable(bq)
    with pm.Model():
        ls = pm.Normal("log_ridge_sd", np.log(0.5), 1.0, initval=float(np.log(sd0)))
        sd = pt.exp(ls); C = pt.linalg.cholesky(pt.eye(L) + sd ** 2 * Aq_t); T = pt.linalg.solve_triangular(C, sd * bq_t, lower=True)
        pm.Potential("ll", 0.5 * pt.dot(T, T) - pt.sum(pt.log(pt.diag(C))))
        tr = pm.sample(draws=nuts.get("draws", 300), tune=nuts.get("tune", 300), chains=nuts.get("chains", 2), cores=nuts.get("cores", 2),
                       target_accept=0.9, random_seed=seed, progressbar=False)
    sm = az.summary(tr, var_names=["log_ridge_sd"])
    return {"max_rhat": float(sm["r_hat"].max()), "rhat": {k: float(v) for k, v in sm["r_hat"].items()}, "ess": {k: float(v) for k, v in sm["ess_bulk"].items()}, "min_ess": float(sm["ess_bulk"].min()),
            "n_div": int(tr.sample_stats["diverging"].sum()), "elapsed_s": time.time() - t0}


def _nuts_diag(sp_, build, yty, n, s, P, x0, nuts, seed):
    """NUTS on the hyperparameters of the collapsed model (coefficients are integrated out exactly). Reports the worst R-hat, smallest
    bulk ESS and divergences over the hyperparameters - the convergence quantities of the PDF's Fig. 2 (middle panel)."""
    import arviz as az
    import pymc as pm
    t0 = time.time()
    with pm.Model():
        xs = [pm.Normal(nm, m, sd, initval=float(x0[i])) for i, (nm, m, sd) in enumerate(zip(sp_.names, sp_.mu, sp_.sd))]
        Aeff, beff, Spop, Spat = build(pt.stack(xs))
        pm.Potential("ll", _marg_loglik_pt(Aeff, beff, yty, n, Spat, Spop, s))
        tr = pm.sample(draws=nuts.get("draws", 300), tune=nuts.get("tune", 300), chains=nuts.get("chains", 2), cores=nuts.get("cores", 2),
                       target_accept=0.9, random_seed=seed, progressbar=False)
    sm = az.summary(tr, var_names=sp_.names)
    return {"max_rhat": float(sm["r_hat"].max()), "rhat": {k: float(v) for k, v in sm["r_hat"].items()}, "ess": {k: float(v) for k, v in sm["ess_bulk"].items()}, "min_ess": float(sm["ess_bulk"].min()),
            "n_div": int(tr.sample_stats["diverging"].sum()), "elapsed_s": time.time() - t0}


def _posterior_means(A, b, S_p, S_pop, s):
    """Exact posterior means (mu, d_p) given hyperparameters. Same algebra as pop_trf_marg.draw_mu_np."""
    P = len(s); Q = 0.0; nu = 0.0
    for p in range(P):
        Lam = A[p] / s[p] ** 2; beta = b[p] / s[p] ** 2; Sp = S_p[p]
        C = np.linalg.cholesky(np.eye(Sp.shape[1]) + Sp.T @ Lam @ Sp)
        T = np.linalg.solve(C, Sp.T); Wb = T.T @ (T @ beta); LW = Lam @ T.T
        Q = Q + Lam - LW @ LW.T; nu = nu + beta - Lam @ Wb
    r = S_pop.shape[1]
    prec = np.eye(r) + S_pop.T @ Q @ S_pop
    mean_eta = np.linalg.solve(prec, S_pop.T @ nu)
    mu = S_pop @ mean_eta
    cov_mu = S_pop @ np.linalg.solve(prec, S_pop.T)
    d = []
    for p in range(P):
        Lam = A[p] / s[p] ** 2; beta = b[p] / s[p] ** 2; Sp = S_p[p]
        M = np.eye(Sp.shape[1]) + Sp.T @ Lam @ Sp
        d.append(Sp @ np.linalg.solve(M, Sp.T @ (beta - Lam @ mu)))
    return mu, np.array(d), cov_mu


def heldout_ll(res, st):
    """Mean held-out log-likelihood per sample (nats), averaged over patients weighted by n; plus per-patient values."""
    th, s = res["theta"], res["s"]
    per = []
    ne = int(st.get("eval_patients", len(s)))          # learning curves: score only the first ne patients, who are in EVERY fit (fixed test set)
    for p in range(ne):
        A, b, yy, n = st["A_te"][p], st["b_te"][p], st["yty_te"][p], st["n_te"][p]
        ss = yy - 2 * th[p] @ b + th[p] @ A @ th[p]
        per.append(-0.5 * np.log(2 * np.pi * s[p] ** 2) - ss / (2 * s[p] ** 2 * n))
    n_te = st["n_te"][:ne]
    return float(np.sum(np.array(per) * n_te) / n_te.sum()), per


def heldout_pearson(res, st):
    """Held-out Pearson r between the prediction X theta_p and y on the test block (both ~zero-mean after training-mean centring),
    averaged over patients -> (mean, per-patient list)."""
    th = res["theta"]; rs = []
    for p in range(int(st.get("eval_patients", len(th)))):
        A, b, yy = st["A_te"][p], st["b_te"][p], st["yty_te"][p]
        v = th[p] @ A @ th[p]
        rs.append(float(th[p] @ b / np.sqrt(max(v * yy, 1e-300))))
    return float(np.mean(rs)), rs


def surface_band(res, taus, knots, zs):
    """90 % credible band (conditional on the fitted hyperparameters) of the population surface at each z -> (lo, hi)."""
    from .stats import hat_weights
    L = len(taus); K = len(knots); D = (K + 2) * L
    W = hat_weights(np.asarray(zs, float), knots); lo = np.zeros((len(zs), L)); hi = np.zeros_like(lo)
    for i, z in enumerate(zs):
        M = np.zeros((L, D)); M[:, :L] = np.eye(L); M[:, L:2 * L] = z * np.eye(L)
        for k in range(K):
            M[:, (2 + k) * L:(3 + k) * L] = W[i, k] * np.eye(L)
        m = M @ res["mu"]; sd = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", M, res["cov"], M), 0, None))
        lo[i], hi[i] = m - 1.645 * sd, m + 1.645 * sd
    return lo, hi


def surface(res, taus, knots, zs):
    """Fitted POPULATION response h(tau | z) at the given z values -> (len(zs), L). Uses the full-layout mean."""
    from .stats import hat_weights
    L = len(taus); mu = res["mu"]; K = len(knots)
    W = hat_weights(np.asarray(zs, float), knots)
    out = np.zeros((len(zs), L))
    for i, z in enumerate(zs):
        out[i] = mu[:L] + z * mu[L:2 * L] + sum(W[i, k] * mu[(2 + k) * L:(3 + k) * L] for k in range(K))
    return out
