"""Collapsed (marginalised) patient-level population TRF  --  the scalable engine behind the "-ss" models.

Why: with ~10^5 samples per patient the likelihood pins the non-centred GP coefficients very tightly, the posterior in
(z, hyperparameter) space is extremely stiff, NUTS saturates its tree depth (BFMI ~ 0.1, R-hat >> 1). The model is LINEAR-GAUSSIAN
in the TRF coefficients, so they can be integrated out EXACTLY; NUTS then samples only the hyperparameters (~10-40 dimensions),
and the population TRF is drawn exactly given each hyperparameter draw.

Model (unit = patient p; k = 0 baseline, 1 surprisal modulation; theta_p = [h0_p ; h1_p] of length 2L)
    theta_p = mu + d_p,   mu ~ N(0, S_pop S_pop'),   d_p ~ N(0, S_p S_p'),   S = blockdiag_k( sd_k * B_k )
    data of patient p enter ONLY through (A_p = X'X, b_p = X'y, yty_p, n_p) with noise sd s_p:
        log p = -n/2 log 2pi - n log s - (yty - 2 theta'b + theta'A theta) / (2 s^2)
B_k = chol(K_k(ell_k)) (GP) or the raised-cosine basis Phi (Model A).
Integrating d_p, then mu (derivation in docs/marginal_likelihood.md):  with Lam = A/s^2, beta = b/s^2,
    M_p = I + S_p' Lam_p S_p,  W_p = S_p M_p^-1 S_p',  Q_p = Lam_p - Lam_p W_p Lam_p,  nu_p = beta_p - Lam_p W_p beta_p
    log p(data) = sum_p [ -n/2 log 2pi - n log s - c/2 + beta'W beta/2 - logdet(M_p)/2 ]  - logdet(I + S_pop' Q S_pop)/2
                  + nu' S_pop (I + S_pop' Q S_pop)^-1 S_pop' nu / 2,           Q = sum Q_p, nu = sum nu_p, c = yty/s^2.
"""
from __future__ import annotations

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from .kernels_pt import _build_kernel_pt
from .pop_trf import PopTRFResult


# ------------------------------------------------------------------ numpy reference (tests + posterior draws of mu)
def _blockdiag(S0, S1):
    a, b = S0.shape; c, d = S1.shape
    out = np.zeros((a + c, b + d)); out[:a, :b] = S0; out[a:, b:] = S1
    return out


def marg_loglik_np(ss, S_p, S_pop, s):
    """Collapsed log marginal likelihood (numpy). S_p: list of (2L, r_p); S_pop: (2L, r); s: (P,) noise sds."""
    A, b, yty, n = ss["XtX"], ss["Xty"], ss["yty"], ss["n"]
    P = len(n); r = S_pop.shape[1]
    ll = 0.0; Q = 0.0; nu = 0.0
    for p in range(P):
        Lam = A[p] / s[p] ** 2; beta = b[p] / s[p] ** 2; c = yty[p] / s[p] ** 2
        Sp = S_p[p]
        M = np.eye(Sp.shape[1]) + Sp.T @ Lam @ Sp
        C = np.linalg.cholesky(M)
        T = np.linalg.solve(C, Sp.T)                       # C^-1 S'  -> W = T'T
        Wb = T.T @ (T @ beta)
        ll += -0.5 * n[p] * np.log(2 * np.pi) - n[p] * np.log(s[p]) - 0.5 * c + 0.5 * beta @ Wb - np.sum(np.log(np.diag(C)))
        LW = Lam @ T.T                                     # (2L, r)
        Q = Q + Lam - LW @ LW.T
        nu = nu + beta - Lam @ Wb
    Mp = np.eye(r) + S_pop.T @ Q @ S_pop
    Cp = np.linalg.cholesky(Mp)
    z = np.linalg.solve(Cp, S_pop.T @ nu)
    return float(ll - np.sum(np.log(np.diag(Cp))) + 0.5 * z @ z)


def draw_mu_np(ss, S_p, S_pop, s, rng):
    """One exact draw of the population TRF mu | hyperparameters, data."""
    A, b = ss["XtX"], ss["Xty"]
    P = len(s); r = S_pop.shape[1]
    Q = 0.0; nu = 0.0
    for p in range(P):
        Lam = A[p] / s[p] ** 2; beta = b[p] / s[p] ** 2; Sp = S_p[p]
        C = np.linalg.cholesky(np.eye(Sp.shape[1]) + Sp.T @ Lam @ Sp)
        T = np.linalg.solve(C, Sp.T); Wb = T.T @ (T @ beta); LW = Lam @ T.T
        Q = Q + Lam - LW @ LW.T; nu = nu + beta - Lam @ Wb
    prec = np.eye(r) + S_pop.T @ Q @ S_pop
    Cp = np.linalg.cholesky(prec)
    mean = np.linalg.solve(prec, S_pop.T @ nu)
    eta = mean + np.linalg.solve(Cp.T, rng.normal(size=r))
    return S_pop @ eta


# --------------------------------------------------------------------------- symbolic version
def _tblock(S0, S1):
    a, b = S0.shape; c, d = S1.shape
    top = pt.concatenate([S0, pt.zeros((a, d))], axis=1)
    bot = pt.concatenate([pt.zeros((c, b)), S1], axis=1)
    return pt.concatenate([top, bot], axis=0)


def _marg_loglik_pt(A, b, yty, n, S_p, S_pop, s):
    P = len(S_p); r = S_pop.shape[1]
    ll = 0.0; Q = 0.0; nu = 0.0
    for p in range(P):
        Lam = A[p] / s[p] ** 2; beta = b[p] / s[p] ** 2; c = yty[p] / s[p] ** 2
        Sp = S_p[p]
        M = pt.eye(Sp.shape[1]) + Sp.T @ Lam @ Sp
        C = pt.linalg.cholesky(M)
        T = pt.linalg.solve_triangular(C, Sp.T, lower=True)
        Wb = T.T @ (T @ beta)
        ll = ll - 0.5 * n[p] * np.log(2 * np.pi) - n[p] * pt.log(s[p]) - 0.5 * c + 0.5 * beta @ Wb - pt.sum(pt.log(pt.diag(C)))
        LW = Lam @ T.T
        Q = Q + Lam - LW @ LW.T
        nu = nu + beta - Lam @ Wb
    Mp = pt.eye(r) + S_pop.T @ Q @ S_pop
    Cp = pt.linalg.cholesky(Mp)
    zz = pt.linalg.solve_triangular(Cp, S_pop.T @ nu, lower=True)
    return ll - pt.sum(pt.log(pt.diag(Cp))) + 0.5 * pt.sum(zz ** 2)


def fit_pop_trf_marg(ss, taus, *, kind="matern52", hierarchy="amplitude", n_basis=20, basis_c=5.0, ell0=100.0,
                     sd0_prior=(0.5, 0.1), tau_hyper_scale=0.3, draws=1000, tune=1000, chains=4, cores=None,
                     target_accept=0.9, seed=0, jitter_rel=None, progressbar=False, noise="plugin", **_ignored):
    """ss: patient-level sufficient statistics (one unit per patient, e.g. from pool_by_patient)."""
    if hierarchy not in ("amplitude", "hyperparameter"):
        raise ValueError("hierarchy must be 'amplitude' or 'hyperparameter'")
    if kind == "raised_cosine" and hierarchy == "hyperparameter":
        raise ValueError("a basis has no length scale: hyperparameter hierarchy needs a GP kind")
    if jitter_rel is None:
        jitter_rel = 1e-4 if kind == "squared_exponential" else 1e-6
    A, b, yty, n_obs = ss["XtX"], ss["Xty"], ss["yty"], ss["n"]
    P, p2, _ = A.shape; L = len(taus); assert p2 == 2 * L
    taus_t = np.asarray(taus, dtype="float64")
    if kind == "raised_cosine":
        from .basis import make_raised_cosine_basis
        Phi = make_raised_cosine_basis(n_basis=n_basis, tau_max=float(taus_t.max()), c=basis_c).eval(taus_t)

    def Bgp(ell):
        return pt.linalg.cholesky(_build_kernel_pt(kind, taus_t, ell, 1.0) + jitter_rel * np.eye(L))

    # noise sd per patient.  "plugin" (default): the residual sd of the full least-squares fit of that patient. With >= 10^4
    # samples and 2L ~ 160 coefficients it is pinned to ~0.1-1 %, and sampling it only adds 8-40 very stiff dimensions
    # (tree depth 9-10, step size ~5e-4).  "hier": hierarchical log-noise, sampled (centred).
    s_plug = np.array([np.sqrt(max(yty[q] - b[q] @ np.linalg.solve(A[q] + 1e-8 * np.trace(A[q]) / p2 * np.eye(p2), b[q]), 1e-12) / n_obs[q])
                       for q in range(P)])
    with pm.Model() as model:
        if noise == "plugin":
            s = pt.as_tensor_variable(s_plug)
        else:
            mu_s = pm.Normal("mu_log_noise", 0.0, 0.5); tau_s = pm.HalfNormal("tau_log_noise", 0.5)
            log_s = pm.Normal("log_noise", mu_s, tau_s, shape=P)
            s = pt.exp(log_s)
        Sp_list, Spop_blocks = [], []
        if hierarchy == "amplitude":
            Bk, sdpop, sdpat = [], [], []
            for k in (0, 1):
                m = sd0_prior[k]
                Bk.append(pt.as_tensor_variable(Phi) if kind == "raised_cosine"
                          else Bgp(pt.exp(pm.Normal(f"log_ell_{k}", np.log(ell0), 0.5))))
                sdpop.append(pt.exp(pm.Normal(f"log_sd_pop_{k}", np.log(m), 1.0)))
                sdpat.append(pm.HalfNormal(f"sd_pat_{k}", sigma=m))
            S_pop = _tblock(sdpop[0] * Bk[0], sdpop[1] * Bk[1])
            S_pat = _tblock(sdpat[0] * Bk[0], sdpat[1] * Bk[1])
            Sp_list = [S_pat] * P
        else:
            Spop_k = []; per_k = []
            for k in (0, 1):
                m = sd0_prior[k]
                ell_pop = pt.exp(pm.Normal(f"log_ell_pop_{k}", np.log(ell0), 0.5))
                sd_pop = pt.exp(pm.Normal(f"log_sd_pop_{k}", np.log(m), 1.0))
                Spop_k.append(sd_pop * Bgp(ell_pop))
                log_ell0 = pm.Normal(f"log_ell_dev_{k}", np.log(ell0), 0.5)
                log_sd0 = pm.Normal(f"log_sd_dev_{k}", np.log(0.5 * m), 1.0)
                t_l = pm.HalfNormal(f"tau_pat_ell_{k}", tau_hyper_scale); t_s = pm.HalfNormal(f"tau_pat_sd_{k}", tau_hyper_scale)
                ra_l = pm.Normal(f"raw_pat_ell_{k}", 0.0, 1.0, shape=P); ra_s = pm.Normal(f"raw_pat_sd_{k}", 0.0, 1.0, shape=P)
                ell_p = pt.exp(log_ell0 + t_l * ra_l); sd_p = pt.exp(log_sd0 + t_s * ra_s)
                pm.Deterministic(f"ell_unit_{k}", ell_p); pm.Deterministic(f"sd_unit_{k}", sd_p)
                per_k.append([sd_p[q] * Bgp(ell_p[q]) for q in range(P)])
            S_pop = _tblock(Spop_k[0], Spop_k[1])
            Sp_list = [_tblock(per_k[0][q], per_k[1][q]) for q in range(P)]
        ll = _marg_loglik_pt(A, b, yty, n_obs, Sp_list, S_pop, s)
        pm.Potential("marg_loglik", ll)
        trace = pm.sample(draws=draws, tune=tune, chains=chains, cores=(cores if cores is not None else chains),
                          target_accept=target_accept, random_seed=seed, progressbar=progressbar)

    # exact conditional draws of the population TRF for every hyperparameter draw
    post = trace.posterior
    C_, D_ = post.sizes["chain"], post.sizes["draw"]
    rng = np.random.default_rng(seed + 12345)
    hp = np.zeros((C_, D_, 2, L))
    g = lambda name: np.asarray(post[name].values)
    for ci in range(C_):
        for di in range(D_):
            sv = s_plug if noise == "plugin" else np.exp(g("log_noise")[ci, di])
            if hierarchy == "amplitude":
                Bn = []
                for k in (0, 1):
                    if kind == "raised_cosine":
                        Bn.append(Phi)
                    else:
                        K = _matern_np(kind, taus_t, float(np.exp(g(f"log_ell_{k}")[ci, di])), jitter_rel); Bn.append(np.linalg.cholesky(K))
                sp_ = [np.exp(g(f"log_sd_pop_{k}")[ci, di]) for k in (0, 1)]; sa_ = [g(f"sd_pat_{k}")[ci, di] for k in (0, 1)]
                S_pop_n = _blockdiag(sp_[0] * Bn[0], sp_[1] * Bn[1]); S_pat_n = _blockdiag(sa_[0] * Bn[0], sa_[1] * Bn[1])
                S_p_n = [S_pat_n] * P
            else:
                Sk = []; per = []
                for k in (0, 1):
                    Sk.append(np.exp(g(f"log_sd_pop_{k}")[ci, di]) * np.linalg.cholesky(
                        _matern_np(kind, taus_t, float(np.exp(g(f"log_ell_pop_{k}")[ci, di])), jitter_rel)))
                    ell_p = g(f"ell_unit_{k}")[ci, di]; sd_p = g(f"sd_unit_{k}")[ci, di]
                    per.append([sd_p[q] * np.linalg.cholesky(_matern_np(kind, taus_t, float(ell_p[q]), jitter_rel)) for q in range(P)])
                S_pop_n = _blockdiag(Sk[0], Sk[1]); S_p_n = [_blockdiag(per[0][q], per[1][q]) for q in range(P)]
            mu = draw_mu_np(ss, S_p_n, S_pop_n, sv, rng)
            hp[ci, di, 0], hp[ci, di, 1] = mu[:L], mu[L:]
    import xarray as xr
    trace.posterior["h_pop"] = xr.DataArray(hp, dims=("chain", "draw", "h_comp", "h_lag"))
    return PopTRFResult(trace=trace, taus=taus_t, kind=kind, ll_unit=np.full((C_, D_, P), np.nan), h_pop=hp)


def _matern_np(kind, taus, ell, jitter_rel):
    r = np.abs(taus[:, None] - taus[None, :]) / ell
    if kind == "matern52":
        s5 = np.sqrt(5.0) * r; K = (1 + s5 + (5.0 / 3.0) * r ** 2) * np.exp(-s5)
    else:
        K = np.exp(-0.5 * r ** 2)
    return K + jitter_rel * np.eye(len(taus))
