import numpy as np
import pytest

pm = pytest.importorskip("pymc")


def test_suffstat_likelihood_identity():
    from mixed_trf.models.pop_trf import loglik_from_suffstats, prepare_suffstats
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6)); th = rng.normal(size=6); y = X @ th + 0.7 * rng.normal(size=400)
    ss = prepare_suffstats([X], [y]); ys = (y - y.mean()) / y.std(); s = 0.8
    Xc = X - X.mean(0)   # design columns are centred (free intercept)
    direct = np.sum(-0.5 * np.log(2 * np.pi * s ** 2) - 0.5 * ((ys - Xc @ th) / s) ** 2)
    via = loglik_from_suffstats(th, ss["XtX"][0], ss["Xty"][0], ss["yty"][0], ss["n"][0], s)
    assert abs(direct - via) < 1e-8


def test_registry_lists_the_ladder():
    from mixed_trf.models.registry import MODELS
    assert {"A-pop", "B-pop-amp", "B-pop-hyp"} <= set(MODELS)


def test_basis_hyperparameter_combination_rejected():
    from mixed_trf.models.pop_trf import fit_pop_trf
    with pytest.raises(ValueError):
        fit_pop_trf({"XtX": np.zeros((1, 4, 4)), "Xty": np.zeros((1, 4)), "yty": np.ones(1), "n": np.ones(1)},
                    [0], np.arange(2.0), kind="raised_cosine", hierarchy="hyperparameter")


def test_intercept_does_not_bias_h0():
    """A response with a nonzero mean must not push a constant offset onto the recovered impulse response."""
    from mixed_trf.models.pop_trf import prepare_suffstats
    rng = np.random.default_rng(1); n, L = 20000, 12
    X = np.zeros((n, L)); on = np.sort(rng.choice(n - L, 900, replace=False))
    for o in on:
        X[o + np.arange(L), np.arange(L)] = 1.0
    h = -np.exp(-0.5 * ((np.arange(L) - 5) / 1.5) ** 2); y = X @ h + 0.3 * rng.normal(size=n)
    ss = prepare_suffstats([X], [y]); sd = y.std()
    th = np.linalg.solve(ss["XtX"][0] + 1e-6 * np.eye(L), ss["Xty"][0]) * sd
    assert abs(th[-1] - h[-1]) < 0.15 and abs(th[0] - h[0]) < 0.15       # tails near zero, not offset by +mean


def test_erpcore_fit_recovers_binary_modulation():
    """Synthetic check of the ERP CORE fitter: known h0, h1 with a binary modulator, isolated events."""
    from mixed_trf.experiments.erpcore import fit_subject
    rng = np.random.default_rng(0)
    fs, n, L = 100.0, 40000, 81
    ev = np.arange(100, n - 100, 120) # 1.2 s spacing
    cond = (rng.random(len(ev)) < 0.5).astype(float); z = (cond - cond.mean()) / cond.std()
    tau = np.arange(L) * 10.0
    h0 = np.exp(-0.5 * ((tau - 200) / 50) ** 2); h1 = -0.5 * np.exp(-0.5 * ((tau - 400) / 60) ** 2)
    y = np.zeros(n)
    for o, zz in zip(ev, z):
        y[o:o + L] += h0 + zz * h1
    y = y + rng.normal(0, 0.5, n); y = (y - y.mean()) / y.std()
    r = fit_subject({"sub": "s", "y": y, "event": ev, "z": z, "raw_cond": cond, "nuis": [], "fs": fs}, L=L)
    est = np.array(r["h1"]); sc = y.std()
    assert np.corrcoef(est, h1)[0, 1] > 0.9
    assert est[40] < 0 and abs(np.argmin(est) - 40) <= 4


def test_collapsed_marginal_likelihood_matches_brute_force_and_pytensor():
    """The collapsed patient-level likelihood equals the log density of the full joint Gaussian (brute force) and its PyTensor twin."""
    import pytensor.tensor as pt
    from mixed_trf.models.pop_trf_marg import _blockdiag, _marg_loglik_pt, marg_loglik_np
    rng = np.random.default_rng(1); P, L, n = 3, 6, 60; D = 2 * L
    taus = np.arange(L) * 10.0
    X = [rng.normal(size=(n, D)) for _ in range(P)]; y = [rng.normal(size=n) for _ in range(P)]

    def K(ell):
        r = np.abs(taus[:, None] - taus[None, :]) / ell
        return (1 + np.sqrt(5) * r + 5 / 3 * r ** 2) * np.exp(-np.sqrt(5) * r) + 1e-6 * np.eye(L)

    Sk = lambda sd, ell: sd * np.linalg.cholesky(K(ell))
    S_pop = _blockdiag(Sk(.7, 40), Sk(.4, 60)); S_p = [_blockdiag(Sk(.3 + .1 * p, 30 + 10 * p), Sk(.2, 50)) for p in range(P)]
    s = np.array([.8, 1.1, .9])
    ss = {"XtX": np.array([x.T @ x for x in X]), "Xty": np.array([x.T @ yy for x, yy in zip(X, y)]),
          "yty": np.array([yy @ yy for yy in y]), "n": np.full(P, float(n))}
    Cov = np.zeros((P * D, P * D))
    for p in range(P):
        for q in range(P):
            Cov[p * D:(p + 1) * D, q * D:(q + 1) * D] = S_pop @ S_pop.T + (S_p[p] @ S_p[p].T if p == q else 0)
    Xb = np.zeros((P * n, P * D))
    for p in range(P):
        Xb[p * n:(p + 1) * n, p * D:(p + 1) * D] = X[p]
    Sy = Xb @ Cov @ Xb.T + np.diag(np.repeat(s ** 2, n)); yy = np.concatenate(y)
    brute = -0.5 * (len(yy) * np.log(2 * np.pi) + np.linalg.slogdet(Sy)[1] + yy @ np.linalg.solve(Sy, yy))
    assert abs(marg_loglik_np(ss, S_p, S_pop, s) - brute) < 1e-8
    sym = _marg_loglik_pt(ss["XtX"], ss["Xty"], ss["yty"], ss["n"], [pt.as_tensor_variable(x) for x in S_p],
                          pt.as_tensor_variable(S_pop), pt.as_tensor_variable(s)).eval()
    assert abs(float(sym) - brute) < 1e-8


def test_pool_by_patient_sums_units():
    from mixed_trf.models.pop_trf import pool_by_patient
    rng = np.random.default_rng(0)
    ss = {"XtX": rng.normal(size=(5, 4, 4)), "Xty": rng.normal(size=(5, 4)), "yty": rng.random(5), "n": np.full(5, 10.0), "y_scale": np.ones(5)}
    out, idx = pool_by_patient(ss, [0, 0, 1, 1, 1])
    assert out["XtX"].shape == (2, 4, 4) and list(idx) == [0, 1]
    assert np.allclose(out["XtX"][1], ss["XtX"][2:].sum(0)) and out["n"][0] == 20.0
